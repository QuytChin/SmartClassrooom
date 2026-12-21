"""Guided YuNet enrollment. Input is unmirrored, preview is mirrored."""
from math import hypot

STEPS = ("Nhìn thẳng", "Quay sang trái", "Quay sang phải", "Ngẩng lên", "Cúi xuống")


def face_position(face, width, height):
    x1, y1, x2, y2 = face["box"]
    if hypot((x1+x2)/width - 1, (y1+y2)/height - 1) > .43:
        return None, "Đưa mặt vào giữa vòng tròn"
    if y2-y1 < height*.32:
        return None, "Đến gần camera hơn"
    if y2-y1 > height*.89:
        return None, "Lùi lại một chút"
    a, b, nose, c, d = face["landmarks_5"]
    dx, dy = b[0]-a[0], b[1]-a[1]
    span = hypot(dx, dy)
    if span < 20 or abs(dy) > .35*span:
        return None, "Giữ đầu thẳng, không nghiêng vai"
    nx, ny = nose[0]-(a[0]+b[0])/2, nose[1]-(a[1]+b[1])/2
    mx, my = (c[0]+d[0]-a[0]-b[0])/2, (c[1]+d[1]-a[1]-b[1])/2
    depth = dx*my-dy*mx
    if depth < .3*span**2:
        return None, "Giữ rõ cả mắt và miệng"
    return ((nx*dx+ny*dy)/span**2, (dx*ny-dy*nx)/depth), ""


def matches_step(index, position, front):
    x, y = position
    if index == 0:
        return abs(x) <= .14 and .32 <= y <= .78
    x, y = x-front[0], y-front[1]
    if index in (1, 2):
        return (x if index == 1 else -x) >= .14 and abs(y) <= .16
    if index in (3, 4):
        return (-y if index == 3 else y) >= .045 and abs(x) <= .24
    return False
