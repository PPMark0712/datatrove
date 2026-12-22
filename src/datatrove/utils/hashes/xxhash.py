import xxhash


def xxhash32(data: str | bytes):
    return xxhash.xxh32_intdigest(data.encode("utf-8") if isinstance(data, str) else data)


def xxhash64(data: str | bytes):
    return xxhash.xxh64_intdigest(data.encode("utf-8") if isinstance(data, str) else data)
