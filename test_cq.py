import sys
try:
    import cadquery as cq
    print("Cadquery imported successfully")
except Exception as e:
    print(f"Exception during import: {e}")
except SystemExit as e:
    print(f"SystemExit during import: {e}")
