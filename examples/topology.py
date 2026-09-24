import zenoh

session = zenoh.open(zenoh.Config())

for reply in session.liveliness().get("**"):
    sample = reply.ok
    if sample:
        key = str(sample.key_expr)
        parts = key.split("/")
        if len(parts) == 3:
            node, direction, channel = parts
            print(f"{node} {direction} {channel}")
