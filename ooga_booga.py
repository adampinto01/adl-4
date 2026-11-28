import json
import sys


def find_json_blocks(text):
    """Return every top-level JSON object or array found in the text."""
    decoder = json.JSONDecoder()
    results = []
    i = 0
    while i < len(text):
        if text[i] in "{[":
            try:
                obj, end = decoder.raw_decode(text, i)
                results.append(obj)
                i = end  # skip past this block so nested JSON isn't duplicated
                continue
            except json.JSONDecodeError:
                pass
        i += 1
    return results


def main():
    if len(sys.argv) != 2:
        print(f"Usage: python {sys.argv[0]} <file>")
        sys.exit(1)

    with open(sys.argv[1], encoding="utf-8") as f:
        text = f.read()

    results = [json.loads(text)]
    print(list(results[0].keys()))


if __name__ == "__main__":
    main()