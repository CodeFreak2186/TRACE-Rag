# Data Directory

This directory contains input data for the Track A pipeline.

## Structure

```
data/
├── novels/           # Novel text files (.txt)
│   └── *.txt         # One file per novel
│
└── backstories/      # Backstory files
    ├── backstories.json    # Or JSON format
    ├── backstories.csv     # Or CSV format
    └── *.txt               # Or individual text files
```

## Novel Format

- Plain text files (.txt)
- UTF-8 encoding
- Chapters can be marked with "Chapter X" headers (optional)
- No size limit (handles 100k+ words)

## Backstory Format

### JSON Format (backstories.json)
```json
{
    "story_000": "The protagonist grew up in poverty...",
    "story_001": "She was raised by her grandmother..."
}
```

### CSV Format (backstories.csv)
```csv
story_id,backstory
story_000,"The protagonist grew up in poverty..."
story_001,"She was raised by her grandmother..."
```

### Individual Files
- Name files as `story_000.txt`, `story_001.txt`, etc.
- Or use novel names: `The Count of Monte Cristo.txt`
