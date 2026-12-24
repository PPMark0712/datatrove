"""Remove near duplicates, writing 3_minhash_deduplication/<language>/4_result/output."""

if __package__:
    from .data_cleaning import main as run_cleaning
else:
    from data_cleaning import main as run_cleaning


def main(argv=None):
    run_cleaning(argv, stage="minhash")


if __name__ == "__main__":
    main()
