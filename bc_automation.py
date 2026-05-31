"""
bc-automation — Extracts contact info from a business card image and creates an Airtable CRM record.

Two modes:
  1. Single image (local path provided): extracts + writes one record
  2. Watch-once: scans a Google Drive folder via service account and processes all new images

Usage:
    python workflows/bc-automation/main.py <image_path> [drive_file_id]
    python workflows/bc-automation/main.py --watch-once
"""

import argparse
import base64
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

import anthropic
from PIL import Image
from dotenv import load_dotenv
from pyairtable import Api
from pydantic import BaseModel, Field

_here = Path(__file__).resolve().parent
_root = _here.parents[1]
load_dotenv(_root / ".env", override=True)
load_dotenv(_here / ".env", override=True)

IMAGE_MIMES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

class FieldValue(BaseModel):
    value: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)


class ContactCard(BaseModel):
    name: FieldValue
    title: FieldValue
    company: FieldValue
    email: FieldValue
    phone: FieldValue
    website: FieldValue
    notes: FieldValue


# ---------------------------------------------------------------------------
# Claude vision extraction
# ---------------------------------------------------------------------------

EXTRACT_PROMPT = """\
You are a business card OCR assistant. Extract all contact information from this business card image.

Return a JSON object with exactly these keys (no extras):
{
  "name":    {"value": "...", "confidence": 0.0-1.0},
  "title":   {"value": "...", "confidence": 0.0-1.0},
  "company": {"value": "...", "confidence": 0.0-1.0},
  "email":   {"value": "...", "confidence": 0.0-1.0},
  "phone":   {"value": "...", "confidence": 0.0-1.0},
  "website": {"value": "...", "confidence": 0.0-1.0},
  "notes":   {"value": "...", "confidence": 0.0-1.0}
}

Rules:
- Use null for value if the field is not present on the card.
- confidence is your certainty the value is correct (1.0 = certain, 0.0 = guessing).
- Set confidence < 0.85 for smudged text, non-Latin script you are unsure about, or ambiguous characters.
- notes captures taglines, slogans, or any text that doesn't fit another field.
- Return only valid JSON — no markdown fences, no explanation.
"""


def _prepare_image(image_path: Path, max_bytes: int = 4_500_000) -> tuple[bytes, str]:
    """Return image bytes, resizing down if over the Claude size limit."""
    raw = image_path.read_bytes()
    mime_type = IMAGE_MIMES.get(image_path.suffix.lower(), "image/jpeg")
    if len(raw) <= max_bytes:
        return raw, mime_type

    img = Image.open(io.BytesIO(raw))
    scale = (max_bytes / len(raw)) ** 0.5
    new_size = (int(img.width * scale), int(img.height * scale))
    img = img.resize(new_size, Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue(), "image/jpeg"


def extract_fields(image_path: Path) -> ContactCard:
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    image_bytes, mime_type = _prepare_image(image_path)
    b64 = base64.standard_b64encode(image_bytes).decode("utf-8")

    message = client.messages.create(
        model="claude-opus-4-8",
        max_tokens=512,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": mime_type, "data": b64},
                },
                {"type": "text", "text": EXTRACT_PROMPT},
            ],
        }],
    )
    data = json.loads(message.content[0].text.strip())
    return ContactCard(**data)


# ---------------------------------------------------------------------------
# Airtable write
# ---------------------------------------------------------------------------

def _flagged_fields(card: ContactCard, threshold: float) -> list[str]:
    return [
        name for name in ContactCard.model_fields
        if getattr(card, name).value is not None
        and getattr(card, name).confidence < threshold
    ]



def create_contact(card: ContactCard, file_id: Optional[str] = None) -> str:
    """Write contact to Airtable. Returns new record ID."""
    api_key = os.environ["AIRTABLE_API_KEY"]
    base_id = os.environ["AIRTABLE_BASE_ID"]
    table_name = os.environ.get("AIRTABLE_CONTACTS_TABLE_NAME", "Contacts")
    threshold = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.85"))

    table = Api(api_key).table(base_id, table_name)
    flagged = _flagged_fields(card, threshold)

    fields: dict = {
        k: v for k, v in {
            "Name": card.name.value,
            "Title": card.title.value,
            "Company": card.company.value,
            "Email": card.email.value,
            "Phone": card.phone.value,
            "Website": card.website.value,
            "Notes": card.notes.value,
        }.items() if v is not None
    }

    # Use direct Drive download URL — works because the watch folder is publicly readable
    if file_id:
        direct_url = f"https://drive.google.com/uc?export=download&id={file_id}"
        fields["Source Image"] = [{"url": direct_url}]
        fields["Drive File ID"] = file_id

    if flagged:
        fields["Review Needed"] = True
        fields["Review Fields"] = ", ".join(flagged)

    for attempt in range(2):
        try:
            return table.create(fields)["id"]
        except Exception as exc:
            if attempt == 0 and "429" in str(exc):
                time.sleep(30)
                continue
            raise


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def run(image_path: str, file_id: Optional[str] = None) -> dict:
    """image_path: local path to image. file_id: Drive file ID for source image link."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    print(f"Extracting fields from {path.name}...")
    card = extract_fields(path)
    print(f"  Name:    {card.name.value} ({card.name.confidence:.0%})")
    print(f"  Company: {card.company.value} ({card.company.confidence:.0%})")
    print(f"  Email:   {card.email.value} ({card.email.confidence:.0%})")

    threshold = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.85"))
    flagged = _flagged_fields(card, threshold)
    if flagged:
        print(f"  ⚠ Flagged for review: {', '.join(flagged)}")

    print("Writing to Airtable...")
    record_id = create_contact(card, file_id)
    print(f"✓ Record created: {record_id}")

    return {"record_id": record_id, "name": card.name.value, "flagged": flagged}


# ---------------------------------------------------------------------------
# Watch mode — scan Drive folder using service account, process new images
# ---------------------------------------------------------------------------

def _drive_client_from_service_account():
    """Build a Drive API client using a service account JSON."""
    from google.oauth2 import service_account
    from googleapiclient.discovery import build

    sa_path = os.environ.get("GOOGLE_SERVICE_ACCOUNT_PATH")
    sa_json = os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON")

    if sa_json:
        info = json.loads(sa_json)
        creds = service_account.Credentials.from_service_account_info(
            info, scopes=["https://www.googleapis.com/auth/drive.readonly"]
        )
    elif sa_path:
        creds = service_account.Credentials.from_service_account_file(
            sa_path, scopes=["https://www.googleapis.com/auth/drive.readonly"]
        )
    else:
        raise EnvironmentError(
            "Set GOOGLE_SERVICE_ACCOUNT_PATH or GOOGLE_SERVICE_ACCOUNT_JSON"
        )

    return build("drive", "v3", credentials=creds, cache_discovery=False)


def _already_processed_file_ids() -> set:
    """Query Airtable for Drive File IDs already processed."""
    api_key = os.environ["AIRTABLE_API_KEY"]
    base_id = os.environ["AIRTABLE_BASE_ID"]
    table_name = os.environ.get("AIRTABLE_CONTACTS_TABLE_NAME", "Contacts")
    table = Api(api_key).table(base_id, table_name)

    seen = set()
    for rec in table.all(fields=["Drive File ID"]):
        fid = rec.get("fields", {}).get("Drive File ID")
        if fid:
            seen.add(fid)
    return seen


def watch_once() -> list:
    """List images in the configured Drive folder and process any not yet in Airtable."""
    folder_id = os.environ.get("GOOGLE_DRIVE_FOLDER_ID")
    if not folder_id:
        raise EnvironmentError("GOOGLE_DRIVE_FOLDER_ID is not set")

    drive = _drive_client_from_service_account()
    seen = _already_processed_file_ids()

    query = (
        f"'{folder_id}' in parents "
        f"and mimeType contains 'image/' "
        f"and trashed = false"
    )
    resp = drive.files().list(q=query, fields="files(id,name,mimeType)").execute()
    files = resp.get("files", [])

    new_files = [f for f in files if f["id"] not in seen]
    print(f"Found {len(files)} image(s) in folder, {len(new_files)} new")

    if not new_files:
        return []

    from googleapiclient.http import MediaIoBaseDownload

    results = []
    for f in new_files:
        file_id, name, mime = f["id"], f["name"], f["mimeType"]
        suffix = "." + mime.split("/")[-1].replace("jpeg", "jpg")
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            try:
                buf = io.BytesIO()
                downloader = MediaIoBaseDownload(buf, drive.files().get_media(fileId=file_id))
                done = False
                while not done:
                    _, done = downloader.next_chunk()
                tmp.write(buf.getvalue())
                tmp.flush()
                result = run(tmp.name, file_id)
                results.append({"file_id": file_id, "name": name, **result})
            except Exception as exc:
                print(f"  ✗ Failed processing {name}: {exc}")
                results.append({"file_id": file_id, "name": name, "error": str(exc)})
            finally:
                try:
                    os.unlink(tmp.name)
                except OSError:
                    pass
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Business card → Airtable CRM")
    parser.add_argument("image_path", nargs="?", help="Local path to a business card image")
    parser.add_argument("file_id", nargs="?", help="Drive file ID for Source Image link")
    parser.add_argument("--watch-once", action="store_true",
                        help="Scan the configured Drive folder and process new images")
    args = parser.parse_args()

    if args.watch_once:
        results = watch_once()
        print(f"\nDone: processed {len(results)} new image(s)")
        for r in results:
            print(f"  - {r.get('name')}: {r.get('record_id') or r.get('error')}")
    elif args.image_path:
        result = run(args.image_path, args.file_id)
        print("\nDone:", result)
    else:
        parser.print_help()
        sys.exit(1)
