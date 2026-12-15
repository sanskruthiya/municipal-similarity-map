"""駅圏: 拡大時に重ねる鉄道路線（国土数値情報 N02-23 鉄道）→ web/data/rail.json。
同じ事業者・路線の区間をつなげて簡略化し、座標は小数 4 桁（約 10m）に丸める。
路線名は rail_names.py で一般的な呼び名にする。
k: 1 新幹線、2 JR の在来線、3 それ以外（公営・民営・第三セクター）。"""
import json, os, urllib.request
import geopandas as gpd
from shapely.ops import linemerge, unary_union

from rail_names import name_map

HERE = os.path.dirname(os.path.abspath(__file__))
ZIP = os.path.join(HERE, "..", "data", "raw", "ksj", "N02-23_GML.zip")
URL = "https://nlftp.mlit.go.jp/ksj/gml/data/N02/N02-23/N02-23_GML.zip"
SRC = f"zip://{ZIP}!UTF-8/N02-23_RailroadSection.shp"
OUT = os.path.join(HERE, "..", "web", "data", "rail.json")
KIND = {1: 1, 2: 2}

if not os.path.exists(ZIP):
    os.makedirs(os.path.dirname(ZIP), exist_ok=True)
    urllib.request.urlretrieve(URL, ZIP)
g = gpd.read_file(SRC, encoding="utf-8").to_crs(4326)
g["k"] = g["N02_002"].astype(int).map(KIND).fillna(3).astype(int)
names = name_map()
feats = []
for (k, line, op), d in g.groupby(["k", "N02_003", "N02_004"]):
    geom = linemerge(unary_union(d.geometry.values)).simplify(0.0002)
    parts = getattr(geom, "geoms", [geom])
    coords = [[[round(x, 4), round(y, 4)] for x, y in p.coords] for p in parts if p.length > 0]
    if coords:
        feats.append({"type": "Feature", "properties": {"k": int(k), "n": names[(op, line)], "o": op},
                      "geometry": {"type": "MultiLineString", "coordinates": coords}})
feats.sort(key=lambda f: -f["properties"]["k"])  # 新幹線を最後（上）に描く
with open(OUT, "w") as f:
    json.dump({"type": "FeatureCollection", "features": feats}, f, ensure_ascii=False, separators=(",", ":"))
print("lines", len(feats), "size MB", round(os.path.getsize(OUT) / 1e6, 2))
