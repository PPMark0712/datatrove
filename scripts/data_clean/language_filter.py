"""Identify languages and write retained JSONL under 1_language_filter/output/<language>."""

if __package__:
    from .data_cleaning import main as run_cleaning
else:
    from data_cleaning import main as run_cleaning


def main(argv=None):
    run_cleaning(argv, stage="language")


if __name__ == "__main__":
    main()
