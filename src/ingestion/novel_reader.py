import pathway as pw
from pathlib import Path


def read_novels(novels_dir: Path) -> pw.Table:
    """
    Read all .txt files from novels_dir into a Pathway table.

    Returns table with columns:
      story_id: filename stem (e.g., "The Count of Monte Cristo")
      source_path: full file path
      raw_text: file contents (UTF-8 decoded)
      file_size: byte length
    """
    novels_dir = Path(novels_dir)

    if not novels_dir.exists():
        raise FileNotFoundError(f"Novels directory not found: {novels_dir}")
    if not novels_dir.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {novels_dir}")

    # Read binary files with metadata (columns: id, _metadata, data)
    table = pw.io.fs.read(
        path=str(novels_dir),
        format="binary",
        mode="static",
        with_metadata=True,
    )

    def process_file(data: bytes, metadata):
        """Extract and validate file contents."""
        # metadata is a JSON dict with keys like 'path', 'mtime', etc.
        path_str = metadata.get("path", "")
        file_path = Path(path_str)
        
        # Filter to .txt files only
        if file_path.suffix.lower() != ".txt":
            raise ValueError(f"Non-.txt file encountered: {path_str}")

        try:
            raw_text = data.decode("utf-8")
        except UnicodeDecodeError as e:
            raise ValueError(f"UTF-8 decoding failed for {path_str}: {e}")

        return {
            "story_id": file_path.stem,
            "source_path": path_str,
            "raw_text": raw_text,
            "file_size": len(data),
        }

    # Apply transformation directly on each row
    result = table.select(
        story_id=pw.apply(lambda m: Path(m.get("path", "")).stem, pw.this._metadata),
        source_path=pw.apply(lambda m: m.get("path", ""), pw.this._metadata),
        raw_text=pw.apply(lambda d: d.decode("utf-8"), pw.this.data),
        file_size=pw.apply(lambda d: len(d), pw.this.data),
    )
    
    return result
