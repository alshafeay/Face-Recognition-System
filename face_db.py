"""
FACE DATABASE - SQLite Backend
Stores face images and their embeddings in a SQLite database.
Works alongside the existing project without modifying any existing files.

Usage:
    python face_db.py              # Scan db_folder/, extract embeddings, save to SQLite + pkl
    python face_db.py --list       # List all persons stored in the database
    python face_db.py --export     # Export SQLite data to representations.pkl (for run.py)
"""

import os
import sys
import sqlite3
import pickle
import numpy as np
import torch
import cv2
from datetime import datetime

# ==================== CONFIGURATION ====================
DB_FILE   = "face_recognition.db"   # SQLite database file
DB_FOLDER = "db_folder/"             # Folder with person sub-directories


# ==================== DATABASE FUNCTIONS ====================

def init_db(db_file: str = DB_FILE) -> sqlite3.Connection:
    """
    Create (or open) the SQLite database and ensure the faces table exists.

    Schema:
        id          INTEGER  PRIMARY KEY AUTOINCREMENT
        person_name TEXT     NOT NULL        -- e.g. "Ahmed"
        image_path  TEXT     NOT NULL        -- relative path to the source image
        embedding   BLOB     NOT NULL        -- 512-d float32 numpy array, serialised with pickle
        created_at  TEXT     NOT NULL        -- ISO-8601 timestamp
    """
    conn = sqlite3.connect(db_file)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS faces (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            person_name TEXT    NOT NULL,
            image_path  TEXT    NOT NULL,
            embedding   BLOB    NOT NULL,
            created_at  TEXT    NOT NULL
        )
    """)
    conn.commit()
    return conn


def add_face(conn: sqlite3.Connection,
             person_name: str,
             image_path: str,
             embedding: np.ndarray) -> int:
    """
    Insert one face embedding into the database.

    Args:
        conn        : open SQLite connection
        person_name : label (e.g. "Ahmed")
        image_path  : path to the source image (used for reference)
        embedding   : 512-d float32 numpy array

    Returns:
        The row-id of the inserted record
    """
    blob = pickle.dumps(embedding)
    cur = conn.execute(
        "INSERT INTO faces (person_name, image_path, embedding, created_at) VALUES (?, ?, ?, ?)",
        (person_name, image_path, blob, datetime.utcnow().isoformat())
    )
    conn.commit()
    return cur.lastrowid


def get_all_embeddings(conn: sqlite3.Connection) -> list:
    """
    Retrieve every face embedding from the database.

    Returns:
        List of [person_name, embedding_array] pairs  (same format as run.py expects)
    """
    rows = conn.execute("SELECT person_name, embedding FROM faces").fetchall()
    result = []
    for name, blob in rows:
        embedding = pickle.loads(blob)
        result.append([name, embedding])
    return result


def list_persons(conn: sqlite3.Connection) -> dict:
    """
    Return a dict  { person_name: count_of_embeddings }
    """
    rows = conn.execute(
        "SELECT person_name, COUNT(*) FROM faces GROUP BY person_name ORDER BY person_name"
    ).fetchall()
    return {row[0]: row[1] for row in rows}


def delete_person(conn: sqlite3.Connection, person_name: str) -> int:
    """Delete all rows for a given person. Returns the number of rows removed."""
    cur = conn.execute("DELETE FROM faces WHERE person_name = ?", (person_name,))
    conn.commit()
    return cur.rowcount


def export_to_pkl(conn: sqlite3.Connection,
                  pkl_path: str | None = None) -> str:
    """
    Export all embeddings to representations.pkl so that run.py can use them
    without any modification.

    Returns the path of the written pkl file.
    """
    if pkl_path is None:
        pkl_path = os.path.join(DB_FOLDER, "representations.pkl")
    database = get_all_embeddings(conn)
    os.makedirs(os.path.dirname(pkl_path) if os.path.dirname(pkl_path) else ".", exist_ok=True)
    with open(pkl_path, "wb") as f:
        pickle.dump(database, f)
    return pkl_path


# ==================== EMBEDDING HELPERS ====================

def _load_models():
    """Load YOLOv8 face detector and FaceNet recogniser (same as run.py)."""
    from facenet_pytorch import InceptionResnetV1
    from ultralytics import YOLO

    print("Loading models ...")
    detector   = YOLO("yolov8l_100e.pt")
    recognizer = InceptionResnetV1(pretrained="vggface2").eval()
    print("Models loaded.\n")
    return detector, recognizer


def _preprocess_face(face_img: np.ndarray) -> torch.Tensor:
    """BGR crop -> normalised (1, 3, 160, 160) float32 tensor."""
    from numpy import asarray
    face_rgb    = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(face_rgb, (160, 160))
    pixels      = asarray(face_resized).astype("float32")
    pixels      = (pixels - pixels.mean()) / pixels.std()
    tensor      = torch.from_numpy(pixels.transpose((2, 0, 1))).float().unsqueeze(0)
    return tensor


def _extract_embedding(tensor: torch.Tensor, recognizer) -> np.ndarray:
    """Run FaceNet and return L2-normalised 512-d vector."""
    with torch.no_grad():
        emb = recognizer(tensor).detach().numpy()
    emb = emb / np.sqrt(np.sum(emb * emb))
    return emb


# ==================== BUILD DB FROM FOLDER ====================

def build_database_from_folder(db_folder: str = DB_FOLDER,
                                db_file: str = DB_FILE,
                                overwrite: bool = False) -> int:
    """
    Scan *db_folder* for person sub-directories, extract a FaceNet embedding
    for every image found, and store everything in the SQLite database.

    Also writes representations.pkl so that the unchanged run.py can use the
    database immediately.

    Args:
        db_folder : root folder that contains one sub-folder per person
        db_file   : path of the SQLite file to create / update
        overwrite : if True, wipe the existing DB before rebuilding

    Returns:
        Total number of embeddings inserted
    """
    if not os.path.isdir(db_folder):
        print(f"ERROR: db_folder not found: {db_folder}")
        return 0

    detector, recognizer = _load_models()

    conn = init_db(db_file)

    if overwrite:
        conn.execute("DELETE FROM faces")
        conn.commit()
        print("Existing embeddings cleared.\n")

    # Already stored images (avoid duplicates on incremental builds)
    existing = set(
        row[0] for row in conn.execute("SELECT image_path FROM faces").fetchall()
    )

    person_folders = sorted(
        d for d in os.listdir(db_folder)
        if os.path.isdir(os.path.join(db_folder, d))
    )

    if not person_folders:
        print(f"No person folders found in {db_folder}")
        conn.close()
        return 0

    total_added = 0

    for person_name in person_folders:
        person_path = os.path.join(db_folder, person_name)
        images = [
            f for f in os.listdir(person_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
        ]

        if not images:
            print(f"  [{person_name}] No images found, skipping.")
            continue

        print(f"  Processing: {person_name}  ({len(images)} images)")
        added = 0

        for img_file in images:
            img_path = os.path.join(person_path, img_file)
            rel_path = img_path  # store full path for reference

            if rel_path in existing:
                print(f"    Skipping (already in DB): {img_file}")
                continue

            img = cv2.imread(img_path)
            if img is None:
                print(f"    Could not load: {img_file}")
                continue

            try:
                tensor    = _preprocess_face(img)
                embedding = _extract_embedding(tensor, recognizer)
                add_face(conn, person_name, rel_path, embedding)
                added += 1
                total_added += 1
                print(f"    + {img_file}")
            except Exception as exc:
                print(f"    Error processing {img_file}: {exc}")

        print(f"    => {added} embeddings added for {person_name}\n")

    # Export to pkl so run.py works without changes
    pkl_path = export_to_pkl(conn)
    print(f"Database saved:  {db_file}  ({total_added} new embeddings added)")
    print(f"Pickle exported: {pkl_path}  (run.py will use this automatically)\n")

    conn.close()
    return total_added


# ==================== CLI ====================

def _cmd_list():
    if not os.path.exists(DB_FILE):
        print("No database found. Run 'python face_db.py' first to build it.")
        return
    conn = init_db(DB_FILE)
    persons = list_persons(conn)
    conn.close()
    if not persons:
        print("Database is empty.")
    else:
        print(f"\nPersons in database ({DB_FILE}):\n")
        for name, count in persons.items():
            print(f"  {name:<30}  {count} embedding(s)")
        print()


def _cmd_export():
    if not os.path.exists(DB_FILE):
        print("No database found. Run 'python face_db.py' first to build it.")
        return
    conn = init_db(DB_FILE)
    path = export_to_pkl(conn)
    conn.close()
    print(f"Exported to: {path}")


if __name__ == "__main__":
    args = sys.argv[1:]

    if "--list" in args:
        _cmd_list()
    elif "--export" in args:
        _cmd_export()
    else:
        print("=" * 60)
        print("  FACE DATABASE BUILDER  (SQLite backend)")
        print("=" * 60 + "\n")
        overwrite = "--overwrite" in args
        n = build_database_from_folder(overwrite=overwrite)
        if n == 0:
            print("\nNo embeddings were added.")
            print(f"\nTo enroll faces run:")
            print(f"  cd build_database && python build_face_database.py")
        else:
            print(f"Done! {n} embedding(s) now stored in '{DB_FILE}'.")
            print("You can now start face recognition:")
            print("  python run.py")
