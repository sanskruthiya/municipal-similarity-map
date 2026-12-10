"""駅圏の栄え方・用途地域の指標に使うデータの取得。
- 令和3年経済センサス-活動調査 500mメッシュ（e-Stat 統計GIS, JGD2011）
  T001163: 産業（中分類）別事業所数及び従業者数、T001164: 産業（小分類）別事業所数及び従業者数
- 国土数値情報 用途地域 A29-19（2019年、都道府県別）
"""
import os, sys, concurrent.futures as cf
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("fetch", os.path.join(HERE, "05_fetch_ksj_mesh.py"))
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)
RAW = fetch.RAW

if __name__ == "__main__":
    meshes = fetch.first_meshes()
    os.makedirs(os.path.join(RAW, "econ"), exist_ok=True)
    os.makedirs(os.path.join(RAW, "ksj", "A29"), exist_ok=True)
    jobs = [(f"{fetch.KSJ}/A29/A29-19/A29-19_{i:02d}_GML.zip", os.path.join(RAW, "ksj", "A29", f"A29-19_{i:02d}_GML.zip"))
            for i in range(1, 48)]
    for sid in ("T001163", "T001164"):
        for m in meshes:
            jobs.append((f"https://www.e-stat.go.jp/gis/statmap-search/data?statsId={sid}&code={m}&downloadType=2",
                         os.path.join(RAW, "econ", f"{sid}_{m}.zip")))
    stat, fatal = {}, []
    with cf.ThreadPoolExecutor(6) as ex:
        for path, s in ex.map(lambda j: fetch.get(*j), jobs):
            stat[s.split()[0]] = stat.get(s.split()[0], 0) + 1
            if s not in ("ok", "cached"):
                print(os.path.basename(path), s)
                if not (os.path.basename(path).startswith("T0011") and s in ("404", "not-zip")):
                    fatal.append(path)
    print(stat)
    if fatal:
        sys.exit(f"{len(fatal)} downloads failed; re-run to retry (cached files are skipped)")
