"""Run Gopher and FineWeb rules, writing 2_quality_filter/<language>/output."""

if __package__:
    from .data_cleaning import main as run_cleaning
else:
    from data_cleaning import main as run_cleaning


def main(argv=None):
    run_cleaning(argv, stage="quality")


if __name__ == "__main__":
    main()
