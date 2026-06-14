"""PKLot dataset utilities — XML parsing and occupancy evaluation helpers."""

import os
import xml.etree.ElementTree as ET

VEHICLE_CLASSES = [2, 3, 5, 7]


def parse_pklot_xml(xml_path):
    """Parse PKLot-style XML and return list of {id, occupied, bbox}."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    spaces = []

    for space in root.findall("space"):
        occupied = int(space.get("occupied", "0"))
        points = []
        contour = space.find("contour")
        if contour is not None:
            for pt in contour.findall("point"):
                points.append((int(pt.get("x")), int(pt.get("y"))))

        if not points:
            continue

        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        bbox = (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        spaces.append({
            "id": space.get("id", str(len(spaces) + 1)),
            "occupied": bool(occupied),
            "bbox": bbox,
        })

    return spaces


def write_pklot_xml(spaces, xml_path):
    """Write PKLot-compatible XML from spot definitions."""
    root = ET.Element("parking")
    for i, space in enumerate(spaces):
        sx, sy, sw, sh = space["bbox"]
        elem = ET.SubElement(root, "space", id=str(i + 1), occupied="1" if space["occupied"] else "0")
        contour = ET.SubElement(elem, "contour")
        corners = [
            (sx, sy), (sx + sw, sy), (sx + sw, sy + sh), (sx, sy + sh)
        ]
        for x, y in corners:
            ET.SubElement(contour, "point", x=str(x), y=str(y))

    tree = ET.ElementTree(root)
    os.makedirs(os.path.dirname(xml_path) or ".", exist_ok=True)
    tree.write(xml_path, encoding="utf-8", xml_declaration=True)


def check_occupancy(spot_bbox, detections):
    """Return True if any vehicle detection overlaps the parking spot."""
    sx, sy, sw, sh = spot_bbox
    for x1, y1, x2, y2 in detections:
        ix1 = max(sx, x1)
        iy1 = max(sy, y1)
        ix2 = min(sx + sw, x2)
        iy2 = min(sy + sh, y2)
        if ix1 < ix2 and iy1 < iy2:
            return True
    return False


def get_vehicle_detections(model, frame, verbose=False):
    """Run YOLO and return list of vehicle bounding boxes."""
    results = model(frame, verbose=verbose)
    detections = []
    for r in results:
        for box in r.boxes:
            if int(box.cls[0]) in VEHICLE_CLASSES:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                detections.append((x1, y1, x2, y2))
    return detections


def find_pklot_samples(data_dir="data/pklot_sample"):
    """Find image/XML pairs in a PKLot-style directory."""
    pairs = []
    if not os.path.isdir(data_dir):
        return pairs

    for root, _, files in os.walk(data_dir):
        for fname in files:
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                base = os.path.splitext(fname)[0]
                xml_path = os.path.join(root, base + ".xml")
                if os.path.exists(xml_path):
                    pairs.append((os.path.join(root, fname), xml_path))

    return sorted(pairs)


def find_full_pklot_samples(data_dir="data/PKLot"):
    """Find image/XML pairs in full PKLot dataset structure."""
    return find_pklot_samples(data_dir)
