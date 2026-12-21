"""Shared observation rectangle on the unmirrored source frame."""
import argparse
from dataclasses import dataclass

import cv2


@dataclass(frozen=True)
class Region:
    left: float = 0
    top: float = 0
    right: float = 1
    bottom: float = 1

    @classmethod
    def parse(cls, value):
        try:
            left, top, right, bottom = map(float, value.split(","))
            if 0 <= left < right <= 1 and 0 <= top < bottom <= 1:
                return cls(left, top, right, bottom)
        except ValueError:
            pass
        raise argparse.ArgumentTypeError("Vùng cần x1,y1,x2,y2 trong [0,1], x1 < x2 và y1 < y2.")

    def __str__(self):
        return ",".join(str(float(x)) for x in (self.left, self.top, self.right, self.bottom))

    def pixels(self, width, height):
        left, top = int(self.left*width), int(self.top*height)
        return (left, top, max(left+1, int(self.right*width)),
                max(top+1, int(self.bottom*height)))

    def select(self, detections, width, height):
        left, top, right, bottom = self.pixels(width, height)
        return [(box, score) for box, score in detections
                if left <= (box[0]+box[2])/2 < right
                and top <= (box[1]+box[3])/2 < bottom]

    def draw(self, image):
        if self != Region():
            height, width = image.shape[:2]
            left, top, right, bottom = self.pixels(width, height)
            cv2.rectangle(image, (left, top), (right-1, bottom-1), (0, 225, 255), 2)


def add_region(parser):
    parser.add_argument("--region", type=Region.parse, default=Region(),
                        help="Vùng đếm x1,y1,x2,y2 theo tỷ lệ ảnh gốc, ví dụ 0.1,0,0.9,1")
