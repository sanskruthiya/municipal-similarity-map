"""駅圏の栄え方と用途地域の指標を作る（13_station_features.py と同じ駅・同じ 3 つの輪）。

- 栄え方: 令和3年経済センサス-活動調査 500mメッシュ（T001163 産業中分類別の事業所数・従業者数）。
  500m メッシュは駅前の輪より粗いので、1 メッシュを 100m 間隔の 25 点に等分して輪に割り当てる（メッシュ内で一様と仮定）。
- 用途地域: 国土数値情報 A29-19。土地利用細分メッシュ（100m）の陸域セルの中心が、どの用途地域に入るかで集計する。
  用途地域がないセル（都市計画区域外・白地など）は「指定なし」として数える。
  ただし A29 にデータがない市区町村（大阪市・豊島区など、提供不可・未収集）のセルは分母からも外し、
  輪の中でデータのあるセルが半分未満なら欠損にする（類似度の計算では KNN で補完）。
"""
import glob, importlib.util, io, os, zipfile
import geopandas as gpd
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("sf", os.path.join(HERE, "13_station_features.py"))
sf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sf)
RAW, PROC = sf.RAW, os.path.join(HERE, "..", "data", "processed")
OUT = os.path.join(PROC, "station_commerce.csv")
SUB = 5  # 500m メッシュを SUB×SUB 点に分ける

ECON = {  # key: (統計表, 見出しの先頭, 事業所数=0 / 従業者数=1)
    "emp": ("T001163", ["Ａ～Ｓ全産業"], 1),
    "retail": ("T001163", ["　Ｉ56", "　Ｉ57", "　Ｉ58", "　Ｉ59", "　Ｉ60"], 1),
    "food": ("T001163", ["　Ｍ75", "　Ｍ76", "　Ｍ77"], 1),
}
ZONES = ["com", "lowres", "ind", "zoned", "cov", "cells"]


def read_econ(path):
    with zipfile.ZipFile(path) as zf:
        name = [n for n in zf.namelist() if n.endswith(".txt")][0]
        raw = zf.read(name).decode("cp932")
    lines = raw.splitlines()
    codes, labels = lines[0].split(","), lines[1].split(",")
    d = pd.read_csv(io.StringIO("\n".join([lines[0]] + lines[2:])), dtype=str)
    return d, codes, labels


def pick(codes, labels, prefixes, which):
    """見出しが prefixes で始まる列のうち、which 番目（0=事業所数, 1=従業者数）に現れる列。男女別の列は除く。"""
    out = []
    for p in prefixes:
        hits = [c for c, l in zip(codes, labels) if l.startswith(p) and "男-" not in l and "女-" not in l]
        out.append(hits[which])
    return out


def econ(rings, nst):
    keys = list(ECON)
    agg = np.zeros((nst, 3, len(keys)))
    tables = sorted({t for t, _, _ in ECON.values()})
    for f in sorted(glob.glob(os.path.join(RAW, "econ", f"{tables[0]}_*.zip"))):
        m = f.rsplit("_", 1)[1][:4]
        vals = []
        for t in tables:
            p = os.path.join(RAW, "econ", f"{t}_{m}.zip")
            d, codes, labels = read_econ(p)
            d = d.set_index("KEY_CODE")
            for k in keys:
                if ECON[k][0] == t:
                    cols = pick(codes, labels, ECON[k][1], ECON[k][2])
                    vals.append(d[cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum(1).rename(k))
        v = pd.concat(vals, axis=1).fillna(0)[keys]
        v = v[v.to_numpy().sum(1) > 0]
        dg = sf.digits(v.index.astype(np.int64), 9)
        lat, lon, dlat, dlon = sf.third_mesh_sw(dg)
        q = dg[8] - 1
        lat = lat + (q // 2) * dlat / 2
        lon = lon + (q % 2) * dlon / 2
        off = (np.arange(SUB) + 0.5) / SUB
        oy, ox = np.meshgrid(off, off, indexing="ij")
        LAT = (lat[:, None] + oy.ravel()[None] * dlat / 2).ravel()
        LON = (lon[:, None] + ox.ravel()[None] * dlon / 2).ravel()
        V = np.repeat(v.to_numpy() / SUB ** 2, SUB ** 2, axis=0)
        P, S, R = rings.assign(LAT, LON)
        np.add.at(agg, (S, R), V[P])
    return agg, keys


def load_zoning():
    frames = []
    for z in sorted(glob.glob(os.path.join(RAW, "ksj", "A29", "A29-19_*_GML.zip"))):
        with zipfile.ZipFile(z) as zf:
            shps = [n for n in zf.namelist() if n.endswith(".shp")]
        for s in shps:
            g = gpd.read_file(f"zip://{z}!{s}", encoding="cp932", columns=["A29_001", "A29_005"])
            frames.append(g.to_crs(4326) if g.crs is not None else g.set_crs(4326))
    g = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=4326)
    n = g["A29_005"].fillna("")
    g["zone"] = np.select([n.str.contains("商業"), n.str.contains("低層住居専用|田園住居"), n.str.contains("工業")],
                          ["com", "lowres", "ind"], "res")
    return g[["zone", "geometry"]], set(g["A29_001"].dropna().astype(str))


def coverage(codes):
    """市区町村ごとに A29 のデータがあるか。政令市の区は市のコード（区の最小コードの 1 の位を 0 にしたもの）で判定する。"""
    m = gpd.read_file(os.path.join(HERE, "..", "data", "geo", "muni_full.shp")).to_crs(4326)
    city = m["name"].str.extract(r"^(.+?市).+区$")[0]
    parent = m["code"].groupby(city).transform(lambda c: f"{int(min(c)) // 10 * 10:05d}")
    m["cov"] = m["code"].isin(codes) | parent.isin(codes)
    print("A29 のない市区町村", (~m["cov"]).sum(), "/", len(m), flush=True)
    return m[["cov", "geometry"]]


def zoning(rings, nst, zg, cov):
    agg = np.zeros((nst, 3, len(ZONES)))
    for f in sorted(glob.glob(os.path.join(RAW, "ksj", "L03b", "L03b_*.parquet"))):
        d = pd.read_parquet(f)
        d = d[~d.cls.isin([1100, 1500, 0])]
        dg = sf.digits(d.mesh.to_numpy(), 10)
        lat, lon, dlat, dlon = sf.third_mesh_sw(dg)
        lat = lat + (dg[8] + 0.5) * dlat / 10
        lon = lon + (dg[9] + 0.5) * dlon / 10
        P, S, R = rings.assign(lat, lon)
        if not len(P):
            continue
        u, inv = np.unique(P, return_inverse=True)
        pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon[u], lat[u]), crs=4326)
        j = gpd.sjoin(pts, zg, how="left", predicate="within")
        j = j[~j.index.duplicated()].sort_index()
        z = j["zone"].to_numpy()
        c = gpd.sjoin(pts, cov, how="left", predicate="within")
        c = c[~c.index.duplicated()].sort_index()["cov"]
        c = (c.isna() | (c == True)).to_numpy()  # 境界の外（海岸など）は従来どおり数える
        cell = np.column_stack([z == "com", z == "lowres", z == "ind", pd.notna(z), np.ones(len(z))]).astype(float) * c[:, None]
        cell = np.column_stack([cell, np.ones(len(z))])
        np.add.at(agg, (S, R), cell[inv])
    return agg


if __name__ == "__main__":
    st = pd.read_csv(os.path.join(PROC, "station_features.csv"), dtype={"id": str, "muni_code": str}).set_index("id")
    rings = sf.Rings(st)
    E, ekeys = econ(rings, len(st)); print("econ done", flush=True)
    zg, codes = load_zoning(); print("zoning polygons", len(zg), flush=True)
    Zn = zoning(rings, len(st), zg, coverage(codes)); print("zoning done", flush=True)

    out = pd.DataFrame(index=st.index)
    e = {k: pd.DataFrame(E[:, :, i], index=st.index, columns=["r0", "r1", "r2"]) for i, k in enumerate(ekeys)}
    for r in ("r0", "r1"):
        km2 = st[f"{r}_land_km2"].where(st[f"{r}_land_km2"] > 0)
        out[f"{r}_retail"] = e["retail"][r] / km2
        out[f"{r}_food"] = e["food"][r] / km2
    pop1 = st["r0_pop"] + st["r1_pop"]
    out["jobs_ratio_1km"] = ((e["emp"]["r0"] + e["emp"]["r1"]) / pop1.where(pop1 >= 100)).clip(upper=1000)
    for k in ekeys:
        out[f"raw_{k}_1km"] = e[k]["r0"] + e[k]["r1"]

    # 用途地域: 分母は輪の中の陸域セルのうち A29 のデータがある市区町村のセル数
    z = {k: pd.DataFrame(Zn[:, :, i], index=st.index, columns=["r0", "r1", "r2"]) for i, k in enumerate(ZONES)}
    cells = z["cov"].where((z["cov"] > 0) & (z["cov"] >= 0.5 * z["cells"]))
    out["r0_zcom"] = z["com"]["r0"] / cells["r0"]
    out["r1_zcom"] = z["com"]["r1"] / cells["r1"]
    out["r1_zlowres"] = z["lowres"]["r1"] / cells["r1"]
    out["r2_zlowres"] = z["lowres"]["r2"] / cells["r2"]
    cov2, cells2 = z["cov"].sum(1), z["cells"].sum(1)  # 2km 以内をまとめて、データのあるセルが半分未満なら欠損
    out["zind_2km"] = z["ind"].sum(1) / cov2.where((cov2 > 0) & (cov2 >= 0.5 * cells2))
    out["r2_znone"] = 1 - z["zoned"]["r2"] / cells["r2"]
    out.to_csv(OUT)
    print(out.describe().T.round(3).to_string())
