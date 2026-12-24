"""Calculate and annotate Chinese GC scores without sampling any documents."""

import os

from datatrove.pipeline.cdf_gc.scoring import add_scoring_args, score_documents, validate_scoring_args
from datatrove.utils.common_argparser import get_common_argparser


def get_args(argv=None):
    parser = get_common_argparser()
    add_scoring_args(parser)
    parser.add_argument("--score-only", action="store_true", help="Accepted for compatibility with cdf_gc.py")
    args = parser.parse_args(argv)
    validate_scoring_args(parser, args)
    return args


def main():
    args = get_args()
    gc_path = os.path.join(args.output_path, "1_gc_data")
    normalized_gc_path = os.path.join(gc_path, "6_normalized_gc")
    annotated_path = os.path.join(args.output_path, "annotated")
    score_documents(args, gc_path, normalized_gc_path, annotated_path)


if __name__ == "__main__":
    main()
