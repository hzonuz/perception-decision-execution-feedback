def area(box):
    left, top, right, bottom = box
    return max(right - left, 0.0) * max(bottom - top, 0.0)


def intersection(first, second):
    width = min(first[2], second[2]) - max(first[0], second[0])
    height = min(first[3], second[3]) - max(first[1], second[1])
    return max(width, 0.0) * max(height, 0.0)


def iou(first, second):
    overlap = intersection(first, second)
    union = area(first) + area(second) - overlap
    return overlap / union if union > 0 else 0.0
