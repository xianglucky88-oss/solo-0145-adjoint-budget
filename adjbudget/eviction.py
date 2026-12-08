def discardable(values, protected, priority):
    return sorted((key for key in values if key not in protected),
                  key=lambda key: (-priority[key], key))
