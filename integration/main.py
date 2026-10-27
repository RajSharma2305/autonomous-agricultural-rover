
from pathlib import Path
import runpy

PROJECT_DIR = Path(__file__).resolve().parent.parent

def find_navigation_script():
    candidates = [
        PROJECT_DIR / "navigation" / "coverage_recovery.py",
        PROJECT_DIR / "navigation" / "navigation" / "coverage_recovery.py",
    ]

    for path in candidates:
        if path.is_file():
            return path

    # Search the navigation folder and its subfolders.
    matches = list(
        (PROJECT_DIR / "navigation").rglob("coverage_recovery.py")
    )

    return matches[0] if matches else None


def main():
    print("=" * 60)
    print("AUTONOMOUS AGRICULTURAL ROVER")
    print("Integrated Demonstration")
    print("=" * 60)

    script = find_navigation_script()

    if script is None:
        print("\nNavigation script not found.")
        print("Available Python files in navigation:")
        folder = PROJECT_DIR / "navigation"

        if folder.exists():
            for path in folder.rglob("*.py"):
                print(" -", path.relative_to(PROJECT_DIR))
        else:
            print("Navigation folder does not exist.")

        print("\nUpdate the filename to match your actual script.")
        return

    print(f"\nNavigation script: {script.relative_to(PROJECT_DIR)}")
    print("\nRunning obstacle-aware coverage demonstration...\n")

    try:
        runpy.run_path(str(script), run_name="__main__")
    except Exception as exc:
        print(f"\nNavigation demonstration failed: {exc}")
        raise

    print("\n" + "=" * 60)
    print("NAVIGATION DEMONSTRATION FINISHED")
    print("Weed detection integration is the next stage.")
    print("=" * 60)


if __name__ == "__main__":
    main()