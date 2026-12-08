def reachable_order(table, output):
    if output not in table:
        raise ValueError(f'unknown output {output!r}')
    marks = {}
    ordered = []
    stack = [(output, False)]
    while stack:
        key, exiting = stack.pop()
        if exiting:
            marks[key] = 2
            ordered.append(key)
            continue
        state = marks.get(key, 0)
        if state == 2:
            continue
        if state == 1:
            raise ValueError(f'cycle through {key!r}')
        if key not in table:
            raise ValueError(f'undefined parent {key!r}')
        marks[key] = 1
        stack.append((key, True))
        stack.extend((parent, False) for parent in reversed(table[key].parents))
    return tuple(ordered)
