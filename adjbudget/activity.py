def derivative_region(program, targets):
    active = set(targets)
    for key in program.order:
        if any(parent in active for parent in program.nodes[key].parents):
            active.add(key)
    return active
