
# CHITTAGONG ROAD INTELLIGENCE DASHBOARD
# Run: cd /d "F:\chittagong roads" && python chittagong_dashboard.py
# Locality statistics are approximate nearest-centre catchments,
# NOT official administrative/neighbourhood boundaries.


from pathlib import Path
from datetime import datetime

import json
import math
import time
import html
import sys
import webbrowser
import warnings

import numpy as np
import pandas as pd
import geopandas as gpd
import osmnx as ox
import networkx as nx

from shapely.geometry import (
    box,
    Polygon,
    LineString,
    Point
)

from shapely.ops import (
    unary_union,
    polygonize
)

from scipy.spatial import cKDTree

warnings.filterwarnings("ignore", category=UserWarning)


warnings.filterwarnings("ignore", category=UserWarning)

# ---------------- SETTINGS ----------------
BASE = Path(__file__).resolve().parent
CACHE, OUT = BASE/"cache", BASE/"output"
DATA, REPORTS = OUT/"data", OUT/"analysis"
for p in (CACHE, OUT, DATA, REPORTS):
    p.mkdir(parents=True, exist_ok=True)

GRAPH_FILE = CACHE/"chittagong_road_network.graphml"
HTML_FILE = OUT/"chittagong_road_dashboard.html"

# Approximate wider Chattogram extent, NOT official CCC boundary.
WEST, SOUTH, EAST, NORTH = 91.72, 22.20, 91.92, 22.48
WGS84, METRIC = "EPSG:4326", "EPSG:32646"
NETWORK_TYPE = "drive_service"
MIN_BLOCK_AREA_M2, MAX_BLOCK_AREA_M2 = 100, 2_000_000
MIN_ROAD_LENGTH_M = 2
MIN_BLOCKS_PER_AREA = 3
MAX_MAP_ROADS = 18000
HEX_RADIUS_M = 620

OVERPASS_SERVERS = [
    "https://overpass.private.coffee/api",
    "https://overpass.kumi.systems/api",
    "https://overpass-api.de/api"
]

# These are search names. Nominatim finds their actual mapped centres.
# Unresolved names are skipped rather than assigned made-up coordinates.
LOCALITIES = [
    "Agrabad", "GEC Circle", "Khulshi", "Nasirabad", "Panchlaish",
    "Muradpur", "Bahaddarhat", "Chawkbazar", "Anderkilla",
    "New Market", "Halishahar", "Lalkhan Bazar", "Oxygen",
    "Patenga", "Chittagong Export Processing Zone", "Kotwali",
    "Tigerpass", "Bakalia", "Foy's Lake"
]

ox.settings.use_cache = True
ox.settings.cache_folder = str(CACHE)
ox.settings.log_console = True
ox.settings.requests_timeout = 300
ox.settings.overpass_rate_limit = True
ox.settings.max_query_area_size = 80_000_000


# ---------------- HELPERS ----------------

def section(title):
    print("\n" + "="*68 + "\n" + title + "\n" + "="*68)

def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (datetime,pd.Timestamp)):
        return value.isoformat()
    if isinstance(value,float):
        return value if math.isfinite(value) else None
    if isinstance(value,(int,str,bool)):
        return value
    try:
        if pd.isna(value): return None
    except (TypeError,ValueError):
        pass
    return str(value)

def json_dump(data):
    return json.dumps(clean(data),ensure_ascii=False,
                      separators=(",",":"),allow_nan=False).replace("</","<\\/")

def lines(geom):
    if geom is None or geom.is_empty: return []
    if geom.geom_type in ("LineString","LinearRing"): return [geom]
    if geom.geom_type in ("MultiLineString","GeometryCollection"):
        out=[]
        for g in geom.geoms: out.extend(lines(g))
        return out
    return []

def polygons(geom):
    if geom is None or geom.is_empty: return []
    if geom.geom_type=="Polygon": return [geom]
    if geom.geom_type in ("MultiPolygon","GeometryCollection"):
        out=[]
        for g in geom.geoms: out.extend(polygons(g))
        return out
    return []


# ---------------- BOUNDARY ----------------

def make_boundary():
    section("STEP 1 — STUDY AREA")
    gdf=gpd.GeoDataFrame(
        {"study_area":["Approximate wider Chattogram study extent"]},
        geometry=[box(WEST,SOUTH,EAST,NORTH)],crs=WGS84)
    area=gdf.to_crs(METRIC).geometry.area.iloc[0]/1e6
    print(f"Approximate extent: {area:,.2f} km²")
    print("This is a rectangle, not the official City Corporation boundary.")
    return gdf,area


# ---------------- ROAD NETWORK ----------------

def get_network(boundary):
    section("STEP 2 — ROAD NETWORK")
    G=None
    if GRAPH_FILE.exists():
        try:
            print("Loading cached road graph...")
            G=ox.load_graphml(filepath=str(GRAPH_FILE))
        except Exception as e:
            print("Cache could not be loaded:",e)

    if G is None:
        last_error=None
        for endpoint in OVERPASS_SERVERS:
            ox.settings.overpass_url=endpoint
            print("Trying Overpass:",endpoint)
            for attempt in range(2):
                try:
                    G=ox.graph_from_polygon(
                        boundary.geometry.iloc[0],
                        network_type=NETWORK_TYPE,
                        simplify=True,retain_all=True,
                        truncate_by_edge=True)
                    if not len(G.nodes):
                        raise RuntimeError("Empty graph")
                    break
                except Exception as e:
                    G=None
                    last_error=e
                    print("Request failed:",str(e)[:250])
                    if attempt==0: time.sleep(25)
            if G is not None: break
        if G is None:
            raise RuntimeError(f"All Overpass endpoints failed: {last_error}")
        ox.save_graphml(G,filepath=str(GRAPH_FILE))
        print("Saved local GraphML cache.")

    G=ox.project_graph(G,to_crs=METRIC)
    G=ox.convert.to_undirected(G)
    nodes,edges=ox.convert.graph_to_gdfs(G)
    study=unary_union(boundary.to_crs(METRIC).geometry.tolist())
    print(f"Nodes: {len(nodes):,} | Edges: {len(edges):,}")
    return G,nodes,edges,study


# ---------------- ROADS ----------------

def make_roads(edges,study):
    section("STEP 3 — ROAD MEASUREMENTS")
    records=[]
    for _,r in edges.reset_index().iterrows():
        for geom in lines(r.geometry.intersection(study)):
            length=geom.length
            if length<MIN_ROAD_LENGTH_M: continue
            c=list(geom.coords)
            if len(c)<2: continue
            direct=math.hypot(c[-1][0]-c[0][0],c[-1][1]-c[0][1])
            straight=min(1.0,direct/length) if length else np.nan
            typ=r.get("highway","unknown")
            if isinstance(typ,list): typ=typ[0] if typ else "unknown"
            name=r.get("name","Unnamed road")
            if isinstance(name,list): name=" / ".join(map(str,name))
            records.append({
                "road_id":len(records)+1,
                "road_name":str(name) if pd.notna(name) else "Unnamed road",
                "road_type":str(typ) if pd.notna(typ) else "unknown",
                "length_m":length,"straightness":straight,
                "sinuosity":1/straight if straight>0 else np.nan,
                "bridge":str(r.get("bridge","no")).lower() not in ("no","none","nan"),
                "tunnel":str(r.get("tunnel","no")).lower() not in ("no","none","nan"),
                "geometry":geom})
    if not records: raise RuntimeError("No road segments extracted.")
    roads=gpd.GeoDataFrame(records,geometry="geometry",crs=METRIC)
    print(f"{len(roads):,} road segments | {roads.length_m.sum()/1000:,.1f} km")
    return roads


# ---------------- BLOCKS + CIRCULARITY ----------------

def make_blocks(roads,study):
    section("STEP 4 — ROAD BLOCKS AND CIRCULARITY")
    linework=[r.geometry for r in roads.itertuples() if not r.bridge and not r.tunnel]
    linework.extend(lines(study.boundary))
    noded=unary_union(linework)
    records=[]
    for poly in polygonize(noded):
        if not study.covers(poly.representative_point()): continue
        for part in polygons(poly.intersection(study)):
            if not part.is_valid: part=part.buffer(0)
            for b in polygons(part):
                area,perim=b.area,b.length
                if area<MIN_BLOCK_AREA_M2 or area>MAX_BLOCK_AREA_M2 or perim<=0: continue
                circ=min(1.0,max(0.0,4*math.pi*area/(perim**2)))
                edge=b.boundary.intersection(study.boundary).length>1
                records.append({
                    "block_id":len(records)+1,"area_m2":area,
                    "area_ha":area/10000,"perimeter_m":perim,
                    "circularity":circ,"edge_block":edge,"geometry":b})
    if not records: raise RuntimeError("No road-enclosed blocks detected.")
    blocks=gpd.GeoDataFrame(records,geometry="geometry",crs=METRIC)
    print(f"Detected: {len(blocks):,}; interior used: {(~blocks.edge_block).sum():,}")
    return blocks


# ---------------- LOCALITY GEOCODING ----------------

def find_localities():
    section("STEP 5 — GEOCODING NAMED LOCALITIES")
    from geopy.geocoders import Nominatim
    from geopy.extra.rate_limiter import RateLimiter
    geolocator=Nominatim(
        user_agent="chittagong_road_intelligence_personal_project",
        timeout=25)
    lookup=RateLimiter(
        geolocator.geocode,min_delay_seconds=1.1,
        swallow_exceptions=True,return_value_on_exception=None)
    found=[]
    for name in LOCALITIES:
        print("Looking up:",name)
        loc=lookup(f"{name}, Chattogram, Bangladesh",
                   exactly_one=True,addressdetails=True)
        if loc is None:
            print("  Not found; skipped.")
            continue
        lat,lon=loc.latitude,loc.longitude
        if not (SOUTH<=lat<=NORTH and WEST<=lon<=EAST):
            print("  Outside study rectangle; skipped.")
            continue
        found.append({
            "area_name":name,"latitude":lat,"longitude":lon,
            "display_address":str(loc.address)})
        print(f"  Found: {lat:.5f}, {lon:.5f}")
    if not found:
        raise RuntimeError("No locality names geocoded. Check Nominatim/internet.")
    points=gpd.GeoDataFrame(
        found,geometry=gpd.points_from_xy(
            [r["longitude"] for r in found],
            [r["latitude"] for r in found]),crs=WGS84).to_crs(METRIC)
    # Remove near-identical results.
    keep=[]
    for i,r in points.iterrows():
        if all(r.geometry.distance(points.loc[k].geometry)>=150 for k in keep):
            keep.append(i)
    points=points.loc[keep].reset_index(drop=True)
    print("Locality centres found:",len(points))
    return points


# ---------------- NEAREST-CENTRE AREA ASSIGNMENT ----------------

def assign_locality(gdf,points):
    out=gdf.copy()
    if out.empty:
        out["area_name"]=[]
        return out
    coords=np.array([(p.x,p.y) for p in points.geometry])
    tree=cKDTree(coords)
    centroids=out.geometry.centroid
    query=np.array([(p.x,p.y) for p in centroids])
    distances,idx=tree.query(query,k=1)
    out["area_name"]=[points.iloc[int(i)].area_name for i in idx]
    out["distance_to_area_centre_m"]=distances
    return out

def locality_analysis(blocks,roads,points):
    section("STEP 6 — CIRCULARITY BY NAMED AREA")
    interior=blocks[~blocks.edge_block].copy()
    ab=assign_locality(interior,points)
    ar=assign_locality(roads,points)

    bstats=ab.groupby("area_name").apply(
        lambda g: pd.Series({
            "blocks_analysed":len(g),
            "mean_circularity":g.circularity.mean(),
            "median_circularity":g.circularity.median(),
            "area_weighted_circularity":np.average(g.circularity,weights=g.area_m2),
            "mean_block_area_ha":g.area_ha.mean()}),
        include_groups=False).reset_index()

    rstats=ar.groupby("area_name").agg(
        road_segments=("road_id","count"),
        road_length_km=("length_m",lambda x:x.sum()/1000),
        mean_road_straightness=("straightness","mean")).reset_index()

    result=points[["area_name","latitude","longitude","display_address"]].merge(
        bstats,on="area_name",how="left").merge(rstats,on="area_name",how="left")
    result["blocks_analysed"]=result.blocks_analysed.fillna(0).astype(int)
    result["road_segments"]=result.road_segments.fillna(0).astype(int)
    result["result_status"]=np.where(
        result.blocks_analysed>=MIN_BLOCKS_PER_AREA,
        "Enough blocks for indicative comparison",
        f"Limited sample: fewer than {MIN_BLOCKS_PER_AREA} blocks")
    result=result.sort_values("mean_circularity",ascending=False,na_position="last").reset_index(drop=True)
    for r in result.itertuples():
        v=f"{r.mean_circularity:.3f}" if pd.notna(r.mean_circularity) else "N/A"
        print(f"{r.area_name}: {v} ({r.blocks_analysed} blocks)")
    return ab,ar,result


# ---------------- HEXAGON GRID ----------------

def make_hex_grid(study):
    minx,miny,maxx,maxy=study.bounds
    radius=HEX_RADIUS_M
    dx,dy=1.5*radius,math.sqrt(3)*radius
    full=3*math.sqrt(3)/2*radius**2
    rec=[]; x=minx-radius; col=0; hid=1
    while x<=maxx+radius:
        y=miny-radius+(col%2)*dy/2
        while y<=maxy+radius:
            coords=[(x+radius*math.cos(math.radians(60*i)),
                     y+radius*math.sin(math.radians(60*i))) for i in range(6)]
            parts=polygons(Polygon(coords).intersection(study))
            if parts:
                geom=unary_union(parts)
                if geom.area>=full*.1:
                    rec.append({"hex_id":hid,"geometry":geom}); hid+=1
            y+=dy
        x+=dx; col+=1
    return gpd.GeoDataFrame(rec,geometry="geometry",crs=METRIC)

def hex_analysis(blocks,grid):
    valid=blocks[~blocks.edge_block][["block_id","circularity","geometry"]].copy()
    valid["geometry"]=valid.geometry.centroid
    joined=gpd.sjoin(valid,grid[["hex_id","geometry"]],how="left",predicate="within")
    agg=joined.dropna(subset=["hex_id"]).groupby("hex_id").agg(
        mean_circularity=("circularity","mean"),
        block_count=("block_id","count")).reset_index()
    grid=grid.merge(agg,on="hex_id",how="left")
    grid["block_count"]=grid.block_count.fillna(0).astype(int)
    return grid


# ---------------- CITY STATISTICS + CONCLUSIONS ----------------

def city_statistics(graph,nodes,roads,blocks,area):
    valid=blocks[~blocks.edge_block]
    boundary=gpd.GeoSeries([box(WEST,SOUTH,EAST,NORTH)],crs=WGS84).to_crs(METRIC).iloc[0]
    inside=nodes[nodes.geometry.apply(boundary.covers)]
    degree=dict(graph.degree())
    intersections=sum(degree.get(n,0)>=3 for n in inside.index)
    deadends=sum(degree.get(n,0)==1 for n in inside.index)
    good=roads.straightness.notna()
    return {
        "study_area_km2":area,
        "total_road_length_km":roads.length_m.sum()/1000,
        "road_density_km_per_km2":roads.length_m.sum()/1000/area,
        "road_segments":len(roads),"network_nodes":len(inside),
        "intersections":int(intersections),"dead_ends":int(deadends),
        "blocks_detected":len(blocks),"blocks_analysed":len(valid),
        "boundary_blocks_excluded":int(blocks.edge_block.sum()),
        "mean_block_circularity":valid.circularity.mean() if len(valid) else np.nan,
        "median_block_circularity":valid.circularity.median() if len(valid) else np.nan,
        "area_weighted_circularity":np.average(valid.circularity,weights=valid.area_m2) if len(valid) else np.nan,
        "mean_road_straightness":np.average(roads.loc[good,"straightness"],weights=roads.loc[good,"length_m"]) if good.any() else np.nan,
        "analysis_date":datetime.now().isoformat(timespec="seconds")}

def make_conclusions(stats,areas):
    usable=areas[(areas.blocks_analysed>=MIN_BLOCKS_PER_AREA)&areas.mean_circularity.notna()]
    out=[]
    m=stats["mean_block_circularity"]
    if pd.notna(m):
        out.append(
            f"The average circularity of {stats['blocks_analysed']:,} interior "
            f"road-enclosed blocks is {m:.3f}. A value nearer 1 means a more "
            "compact, circle-like block; a lower value means a more elongated "
            "or irregular shape.")
    if len(usable)>=2:
        hi=usable.loc[usable.mean_circularity.idxmax()]
        lo=usable.loc[usable.mean_circularity.idxmin()]
        out.append(
            f"Among named locality catchments with enough mapped blocks, "
            f"{hi.area_name} has the highest average circularity ({hi.mean_circularity:.3f}), "
            f"while {lo.area_name} has the lowest ({lo.mean_circularity:.3f}). "
            f"The difference is {hi.mean_circularity-lo.mean_circularity:.3f}.")
        out.append(
            f"{len(usable)} named catchments have at least {MIN_BLOCKS_PER_AREA} "
            "blocks and are included in the indicative comparison. Other areas "
            "are shown but not ranked.")
    else:
        out.append("Too few named catchments have sufficient block counts for an area ranking.")
    out.append(
        f"The extracted network contains {stats['total_road_length_km']:,.1f} km "
        f"of mapped roads inside an approximate {stats['study_area_km2']:,.1f} km² "
        "rectangle. The rectangle includes non-urban land and water, so road "
        "density is not a built-up-area-only measure.")
    out.append(
        "These results describe mapped geometry, not traffic, safety, walkability, "
        "accessibility or planning quality. OSM completeness and the approximate "
        "locality catchments can affect the results.")
    return out


# ---------------- GEOJSON + DASHBOARD ----------------

def make_geojson(gdf,fields,simplify=0):
    if gdf.empty:
        return {"type":"FeatureCollection","features":[]}
    x=gdf[fields+["geometry"]].copy()
    if simplify:
        x["geometry"]=x.geometry.simplify(simplify,preserve_topology=True)
    return json.loads(x.to_crs(WGS84).to_json(drop_id=True))

def create_dashboard(boundary,roads,blocks,points,areas,hexes,stats,conclusions,roadtypes):
    section("STEP 8 — CREATING THE HTML DASHBOARD")
    maproads=roads
    if len(maproads)>MAX_MAP_ROADS:
        maproads=maproads.iloc[::math.ceil(len(maproads)/MAX_MAP_ROADS)].copy()
    usable=areas[(areas.blocks_analysed>=MIN_BLOCKS_PER_AREA)&areas.mean_circularity.notna()].sort_values("mean_circularity")
    scatter=blocks[~blocks.edge_block][["area_ha","circularity"]].dropna()
    if len(scatter)>2500: scatter=scatter.iloc[::math.ceil(len(scatter)/2500)]

    data={
        "boundary":make_geojson(boundary,["study_area"]),
        "roads":make_geojson(maproads,["road_id","road_name","road_type","length_m","straightness"],5),
        "blocks":make_geojson(blocks,["block_id","area_ha","circularity","edge_block"],2),
        "places":make_geojson(points,["area_name","display_address"]),
        "hexes":make_geojson(hexes,["hex_id","mean_circularity","block_count"],5),
        "area_names":areas[["area_name","blocks_analysed","mean_circularity","median_circularity","road_length_km","result_status"]].to_dict("records"),
        "area_chart_names":usable.area_name.tolist(),
        "area_chart_values":[float(v) for v in usable.mean_circularity],
        "scatter_area":[float(v) for v in scatter.area_ha],
        "scatter_circularity":[float(v) for v in scatter.circularity],
        "road_type_names":roadtypes.road_type.astype(str).tolist(),
        "road_type_km":[float(v) for v in roadtypes.total_length_km]}
    payload=json_dump(data)

    cards=[
        ("Mapped road length",f"{stats['total_road_length_km']:,.1f} km","All extracted road segments"),
        ("Blocks analysed",f"{stats['blocks_analysed']:,}","Interior enclosed spaces"),
        ("Average circularity",f"{stats['mean_block_circularity']:.3f}" if pd.notna(stats["mean_block_circularity"]) else "N/A","Nearer 1 = more circle-like"),
        ("Named areas found",str(len(points)),"Geocoded locality centres"),
        ("Intersections",f"{stats['intersections']:,}","Nodes connected to 3+ road segments"),
        ("Road density",f"{stats['road_density_km_per_km2']:.2f} km/km²","Across the full study rectangle")]
    cardhtml="".join(f'<article class="kpi"><span>{html.escape(a)}</span><b>{html.escape(b)}</b><small>{html.escape(c)}</small></article>' for a,b,c in cards)
    rows=""
    for r in areas.itertuples():
        mean="Not enough data" if pd.isna(r.mean_circularity) else f"{r.mean_circularity:.3f}"
        med="—" if pd.isna(r.median_circularity) else f"{r.median_circularity:.3f}"
        road="—" if pd.isna(r.road_length_km) else f"{r.road_length_km:.1f}"
        rows+=f"<tr><td><b>{html.escape(r.area_name)}</b></td><td>{mean}</td><td>{med}</td><td>{r.blocks_analysed}</td><td>{road}</td><td>{html.escape(r.result_status)}</td></tr>"
    conclusionhtml="".join(f"<li>{html.escape(x)}</li>" for x in conclusions)
    stamp=datetime.now().strftime("%d %B %Y, %I:%M %p")

    page=r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chattogram Road Intelligence</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:#192d45;font-family:Inter,"Segoe UI",Arial,sans-serif}
header{background:linear-gradient(120deg,#10243b,#245474);color:white;padding:36px 5%}.eyebrow{font-size:11px;letter-spacing:2px;color:#bad0e2;font-weight:bold}
h1{font-size:clamp(30px,5vw,48px);letter-spacing:-1.5px;margin:12px 0}header p{max-width:850px;color:#d7e4ef;line-height:1.7;font-size:15px}.stamp{font-size:11px;color:#c6d7e5}
main{max-width:1450px;margin:auto;padding:25px 4%}section{margin:30px 0}.heading h2{font-size:23px;margin:0 0 7px}.heading p{font-size:13px;color:#718197;line-height:1.6;margin:0 0 16px}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}.kpi,.panel,.chartbox{background:white;border:1px solid #e4eaf1;border-radius:14px;padding:19px;min-width:0;box-shadow:0 3px 12px #19314a08}
.kpi span{display:block;font-size:12px;color:#718197;font-weight:650}.kpi b{display:block;font-size:clamp(23px,3vw,32px);margin:12px 0 6px}.kpi small{font-size:11px;color:#718197}
#map{height:590px;border-radius:10px}.help{font-size:11px;color:#718197;padding-top:10px}.two{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px}
.chartbox h3{font-size:15px;margin:0 0 6px}.chartbox p{font-size:12px;color:#718197;line-height:1.5;margin:0}.chart{height:350px;width:100%}
table{border-collapse:collapse;width:100%;font-size:12px}th,td{padding:12px 10px;border-bottom:1px solid #e7edf3;text-align:left;white-space:nowrap}th{background:#f7f9fc;color:#687b91}.tablewrap{overflow-x:auto}
.conclusion{background:#fff;border:1px solid #e4eaf1;border-radius:14px;padding:20px}.conclusion li{font-size:13px;line-height:1.75;padding:7px 0}
.note{font-size:12px;color:#687b91;line-height:1.85}footer{background:#14283f;color:#cbd8e5;text-align:center;padding:25px;font-size:11px;line-height:1.8}
@media(max-width:850px){.two{grid-template-columns:1fr}}@media(max-width:550px){.grid{grid-template-columns:1fr}#map{height:430px}}
</style></head><body>
<header><div class="eyebrow">URBAN SPATIAL EXPLORATION · BANGLADESH</div><h1>Chattogram Road Intelligence</h1>
<p>A simple visual exploration of how road blocks are shaped and how patterns differ around familiar places such as Agrabad, GEC Circle, Khulshi and Panchlaish.</p><div class="stamp">OpenStreetMap data · Generated __DATE__ · Exploratory, not an official planning assessment</div></header>
<main>
<section><div class="heading"><h2>Chattogram at a glance</h2><p>Six key numbers describing the mapped road network and spaces enclosed by streets.</p></div><div class="grid">__CARDS__</div></section>
<section><div class="heading"><h2>Explore the map</h2><p>Use the layer selector at the top-right. Click a named marker or a coloured block for details.</p></div><div class="panel"><div id="map"></div><div class="help">Named locality statistics use approximate nearest-centre catchments, not official neighbourhood boundaries.</div></div></section>
<section><div class="heading"><h2>How circular are the blocks in each named area?</h2><p>Each detected block is assigned to its nearest geocoded locality centre. Only areas with at least three blocks are ranked.</p></div><div class="two">
<div class="chartbox"><h3>Average circularity by area</h3><p>Higher values mean more compact, circle-like blocks.</p><div id="areaChart" class="chart"></div></div>
<div class="chartbox"><h3>Named-area results</h3><p>Areas with too few blocks are not confidently ranked.</p><div class="tablewrap"><table><thead><tr><th>Area</th><th>Mean</th><th>Median</th><th>Blocks</th><th>Road km</th><th>Data status</th></tr></thead><tbody>__ROWS__</tbody></table></div></div>
</div></section>
<section><div class="heading"><h2>Overall conclusions</h2><p>Generated from this run's calculated results.</p></div><div class="conclusion"><ul>__CONCLUSIONS__</ul></div></section>
<section><div class="heading"><h2>Understanding the shapes</h2><p>Distribution of block shapes and the relationship between block size and circularity.</p></div><div class="two">
<div class="chartbox"><h3>Block circularity distribution</h3><p>Number of blocks in each circularity range.</p><div id="hist" class="chart"></div></div>
<div class="chartbox"><h3>Block size vs circularity</h3><p>Each dot represents one detected block.</p><div id="scatter" class="chart"></div></div>
</div></section>
<section><div class="heading"><h2>Road network patterns</h2><p>Road categories come from OpenStreetMap road tags.</p></div><div class="two">
<div class="chartbox"><h3>Road categories by total length</h3><div id="roadchart" class="chart"></div></div>
<div class="panel note"><b>Block circularity:</b> 4π × area ÷ perimeter². A circle scores 1; a square about 0.785. Long or irregular blocks score lower.<br><br>
<b>Road straightness:</b> direct endpoint distance divided by actual segment length. Near 1 means relatively straight.<br><br>
<b>Road density:</b> mapped road kilometres divided by the full study-area square kilometres.<br><br>
<b>Intersection:</b> a network point connected to at least three road segments.</div></div></section>
<section><div class="heading"><h2>Important limitations</h2></div><div class="panel note"><ul>
<li>The study extent is an approximate rectangle, not the official City Corporation boundary. It includes non-urban land and water.</li>
<li>Agrabad/GEC/etc results are nearest-locality-centre catchments, not official neighbourhood polygons.</li>
<li>OpenStreetMap is community-maintained; missing roads affect detected blocks and ratios.</li>
<li>Blocks touching the artificial outer boundary are excluded from the main averages.</li>
<li>Bridges and tunnels are excluded from block-forming linework to reduce false intersections.</li>
<li>Circularity describes enclosed-space shape, not traffic, safety, walkability, accessibility or planning quality.</li>
<li>The map may show a simplified road sample for speed. CSV and GeoPackage exports retain all extracted roads.</li>
</ul></div></section>
<section><div class="heading"><h2>Download the data</h2></div><div class="panel note">
<a href="data/city_statistics.csv">City statistics</a> · <a href="data/locality_circularity.csv">Locality circularity</a> ·
<a href="data/road_segments.csv">Road segments</a> · <a href="data/road_blocks.csv">Road blocks</a> ·
<a href="data/locality_centres.csv">Locality centres</a> · <a href="data/chittagong_spatial_data.gpkg">GIS GeoPackage</a> ·
<a href="analysis/analysis_summary.json">Analysis JSON</a></div></section>
</main><footer>CHITTAGONG ROAD INTELLIGENCE · Python + OpenStreetMap<br>© OpenStreetMap contributors · Generated __DATE__</footer>
<script>
const D=__DATA__;
const map=L.map("map",{preferCanvas:true}).setView([22.34,91.82],12);
L.tileLayer("https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png",{attribution:"© OpenStreetMap contributors © CARTO",subdomains:"abcd",maxZoom:20}).addTo(map);
L.control.scale().addTo(map);map.fitBounds([[22.20,91.72],[22.48,91.92]]);
function colour(v){return v==null?"#cbd5e1":`hsl(${Math.max(0,Math.min(120,v*120))},65%,42%)`;}
const boundary=L.geoJSON(D.boundary,{style:{color:"#d33",weight:2,fillOpacity:0}}).addTo(map);
const blocks=L.geoJSON(D.blocks,{style:f=>({color:"#53657a",weight:.5,fillColor:f.properties.edge_block?"#cbd5e1":colour(f.properties.circularity),fillOpacity:.72}),onEachFeature:(f,l)=>{let p=f.properties;l.bindPopup(`<b>Block ${p.block_id}</b><br>Area: ${Number(p.area_ha).toFixed(3)} ha<br>Circularity: ${Number(p.circularity).toFixed(3)}${p.edge_block?"<br>Outer-edge block, excluded from averages":""}`);}}).addTo(map);
const roads=L.geoJSON(D.roads,{style:{color:"#34495e",weight:1,opacity:.7},onEachFeature:(f,l)=>{let p=f.properties;l.bindTooltip(`${p.road_name}<br>${p.road_type}<br>${Number(p.length_m).toFixed(0)} m`);}});
const hexes=L.geoJSON(D.hexes,{style:f=>({color:"#fff",weight:1,fillColor:colour(f.properties.mean_circularity),fillOpacity:.6})});
const places=L.geoJSON(D.places,{pointToLayer:(f,ll)=>L.circleMarker(ll,{radius:7,color:"#fff",weight:2,fillColor:"#df7928",fillOpacity:1}),onEachFeature:(f,l)=>l.bindPopup(`<b>${f.properties.area_name}</b><br>${f.properties.display_address}`)}).addTo(map);
L.control.layers({"Light basemap":L.tileLayer("https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png")},{"Road blocks / circularity":blocks,"Road network":roads,"Neighbourhood grid":hexes,"Named area centres":places,"Study boundary":boundary},{collapsed:false}).addTo(map);
const layout={paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(0,0,0,0)",font:{family:"Segoe UI,Arial",color:"#52657a",size:11},margin:{l:55,r:15,t:15,b:50},xaxis:{gridcolor:"#edf1f5"},yaxis:{gridcolor:"#edf1f5"}},cfg={responsive:true,displaylogo:false};
function empty(id){document.getElementById(id).innerHTML="<p style='padding:30px;color:#718197'>Not enough data to show this chart.</p>";}
if(D.area_chart_values.length){Plotly.newPlot("areaChart",[{x:D.area_chart_values,y:D.area_chart_names,type:"bar",orientation:"h",marker:{color:D.area_chart_values.map(colour)},hovertemplate:"%{y}<br>Mean circularity: %{x:.3f}<extra></extra>"}],{...layout,xaxis:{...layout.xaxis,title:"Mean circularity",range:[0,1]},yaxis:{...layout.yaxis,automargin:true}},cfg);}else empty("areaChart");
const circ=D.blocks.features.filter(f=>!f.properties.edge_block).map(f=>f.properties.circularity);
if(circ.length){Plotly.newPlot("hist",[{x:circ,type:"histogram",nbinsx:25,marker:{color:"#2864b4"}}],{...layout,xaxis:{...layout.xaxis,title:"Circularity",range:[0,1]},yaxis:{...layout.yaxis,title:"Number of blocks"}},cfg);}else empty("hist");
if(D.scatter_area.length){Plotly.newPlot("scatter",[{x:D.scatter_area,y:D.scatter_circularity,type:"scatter",mode:"markers",marker:{color:"#0d9488",size:6,opacity:.55}}],{...layout,xaxis:{...layout.xaxis,title:"Block area (hectares)",type:"log"},yaxis:{...layout.yaxis,title:"Circularity",range:[0,1]}},cfg);}else empty("scatter");
if(D.road_type_names.length){Plotly.newPlot("roadchart",[{x:D.road_type_km,y:D.road_type_names,type:"bar",orientation:"h",marker:{color:"#2864b4"}}],{...layout,margin:{l:110,r:15,t:15,b:45},xaxis:{...layout.xaxis,title:"Total length (km)"},yaxis:{...layout.yaxis,automargin:true}},cfg);}else empty("roadchart");
</script></body></html>'''

    page=(page.replace("__DATE__",html.escape(stamp))
              .replace("__CARDS__",cardhtml)
              .replace("__ROWS__",rows)
              .replace("__CONCLUSIONS__",conclusionhtml)
              .replace("__DATA__",payload))
    HTML_FILE.write_text(page,encoding="utf-8")
    print("Dashboard generated:",HTML_FILE)


# ---------------- EXPORTS ----------------

def export_all(boundary,roads,blocks,points,hexes,areas,stats,roadtypes,conclusion_text):
    section("STEP 9 — EXPORTING DATA")
    roads.drop(columns="geometry").to_csv(DATA/"road_segments.csv",index=False)
    blocks.drop(columns="geometry").to_csv(DATA/"road_blocks.csv",index=False)
    points.drop(columns="geometry").to_csv(DATA/"locality_centres.csv",index=False)
    hexes.drop(columns="geometry").to_csv(DATA/"neighbourhood_hexagons.csv",index=False)
    areas.to_csv(DATA/"locality_circularity.csv",index=False)
    pd.DataFrame([clean(stats)]).to_csv(DATA/"city_statistics.csv",index=False)
    roadtypes.to_csv(DATA/"road_type_statistics.csv",index=False)
    (REPORTS/"analysis_summary.json").write_text(
        json_dump({"citywide":stats,"localities":areas.to_dict("records"),
                   "conclusions":conclusion_text}),encoding="utf-8")
    (REPORTS/"methodology.txt").write_text(
        "Locality results are nearest-geocoded-centre catchments, not official "
        "neighbourhood polygons. Centres are geocoded with OpenStreetMap "
        "Nominatim. Each block and road is assigned to its nearest centre. "
        "Circularity = 4*pi*area/perimeter^2. The study extent is a rectangle, "
        "not the official City Corporation boundary.",encoding="utf-8")
    gpkg=DATA/"chittagong_spatial_data.gpkg"
    if gpkg.exists(): gpkg.unlink()
    boundary.to_file(gpkg,layer="study_extent",driver="GPKG")
    roads.to_file(gpkg,layer="road_segments",driver="GPKG")
    blocks.to_file(gpkg,layer="road_blocks",driver="GPKG")
    points.to_file(gpkg,layer="locality_centres",driver="GPKG")
    hexes.to_file(gpkg,layer="hexagons",driver="GPKG")
    print("CSV, JSON and GeoPackage exports completed.")



# =====================================================================
# PUBLIC UTILITY ANALYSIS EXTENSION
# Adds: connectivity, network access to facilities, potential service
# gaps, infrastructure screening priorities, and public-facing dashboard.
# Locality zones remain nearest-centre approximations, not official areas.
# =====================================================================

FACILITY_CACHE = CACHE / "osm_public_facilities.geojson"
FACILITY_TAGS_PUBLIC = {
    "amenity": [
        "hospital", "clinic", "doctors", "pharmacy", "school", "college",
        "university", "marketplace", "fire_station", "police",
        "bus_station", "community_centre", "library"
    ],
    "highway": ["bus_stop"],
    "public_transport": ["platform", "station"]
}
FACILITY_GROUPS_PUBLIC = {
    "Healthcare": {"hospital", "clinic", "doctors", "pharmacy"},
    "Education": {"school", "college", "university"},
    "Markets": {"marketplace"},
    "Emergency": {"fire_station", "police"},
    "Transport": {"bus_station", "bus_stop", "platform", "station"},
    "Community": {"community_centre", "library"}
}

def download_public_facilities(boundary_wgs84):
    section("STEP 6: DOWNLOADING PUBLIC FACILITY LOCATIONS")
    if FACILITY_CACHE.exists():
        try:
            print("Loading cached public facilities...")
            return gpd.read_file(FACILITY_CACHE).to_crs(METRIC)
        except Exception as exc:
            print("Facility cache unavailable:", exc)

    from osmnx import features
    last_error = None
    result = None
    for endpoint in OVERPASS_SERVERS:
        ox.settings.overpass_url = endpoint
        try:
            print("Requesting mapped facilities from", endpoint)
            result = ox.features_from_polygon(
                boundary_wgs84, tags=FACILITY_TAGS_PUBLIC
            )
            break
        except Exception as exc:
            last_error = exc
            print("Facility request failed:", str(exc)[:220])
            time.sleep(8)

    if result is None or result.empty:
        print("WARNING: facility download failed. Facility-based analysis will be marked unavailable.")
        return gpd.GeoDataFrame(
            columns=["facility_name", "facility_type", "facility_group", "geometry"],
            geometry="geometry", crs=METRIC
        )

    rows = []
    for _, r in result.iterrows():
        geom = r.geometry
        if geom is None or geom.is_empty:
            continue
        if geom.geom_type != "Point":
            geom = geom.representative_point()
        amenity = str(r.get("amenity", "") or "")
        highway = str(r.get("highway", "") or "")
        pt = str(r.get("public_transport", "") or "")
        kind = amenity or highway or pt
        group = next(
            (g for g, kinds in FACILITY_GROUPS_PUBLIC.items() if kind in kinds),
            "Other"
        )
        name = r.get("name", "Unnamed facility")
        if isinstance(name, list):
            name = " / ".join(map(str, name))
        rows.append({
            "facility_name": str(name) if pd.notna(name) else "Unnamed facility",
            "facility_type": kind,
            "facility_group": group,
            "geometry": geom
        })

    facilities = gpd.GeoDataFrame(rows, geometry="geometry", crs=result.crs).to_crs(METRIC)
    if not facilities.empty:
        facilities.to_crs("EPSG:4326").to_file(FACILITY_CACHE, driver="GeoJSON")
    print("Mapped public facility objects:", len(facilities))
    return facilities


def nearest_graph_node_safe(graph, point):
    try:
        return ox.distance.nearest_nodes(graph, X=point.x, Y=point.y)
    except Exception:
        return None


def percentile_rank(series, higher_is_better=True):
    s = pd.to_numeric(series, errors="coerce")
    if s.notna().sum() <= 1:
        return pd.Series([50.0 if pd.notna(v) else np.nan for v in s], index=s.index)
    rank = s.rank(pct=True)
    if not higher_is_better:
        rank = 1 - rank
    return (rank * 100).round(1)


def calculate_public_area_indicators(graph, nodes, roads, blocks, facilities, points):
    section("STEP 7: CALCULATING CONNECTIVITY AND PUBLIC SERVICE ACCESS")
    node_table = nodes.copy()
    node_table["node_id"] = node_table.index
    node_table = assign_locality(node_table, points)
    degree = dict(graph.degree())
    node_table["degree"] = [degree.get(n, 0) for n in node_table.node_id]
    node_table["intersection"] = node_table.degree >= 3
    node_table["dead_end"] = node_table.degree == 1

    road_table = assign_locality(roads, points)
    interior_blocks = blocks[~blocks.edge_block].copy()
    block_table = assign_locality(interior_blocks, points)
    facility_table = (
        assign_locality(facilities, points)
        if not facilities.empty else facilities.copy()
    )

    # Approximate catchment area by assigning clipped hexagons to nearest locality.
    study = unary_union(gpd.GeoSeries([box(WEST, SOUTH, EAST, NORTH)],
                                      crs="EPSG:4326").to_crs(METRIC).tolist())
    hexes = make_hex_grid(study)
    hexes = assign_locality(hexes, points)
    catchment_area = hexes.groupby("area_name").geometry.apply(
        lambda geoms: sum(g.area for g in geoms) / 1e6
    ).to_dict()

    # Multi-source shortest paths: each graph node receives distance to nearest
    # mapped facility of each type along the drivable road network.
    distance_maps = {}
    if not facilities.empty:
        for group in sorted(set(facilities.facility_group)):
            source_nodes = set()
            for geom in facilities.loc[
                facilities.facility_group == group, "geometry"
            ]:
                node = nearest_graph_node_safe(graph, geom)
                if node is not None:
                    source_nodes.add(node)
            if source_nodes:
                try:
                    distance_maps[group] = nx.multi_source_dijkstra_path_length(
                        nx.Graph(graph), source_nodes, weight="length"
                    )
                except Exception as exc:
                    print("Distance calculation skipped for", group, exc)

    rows = []

    for _, place in points.iterrows():
        name = place.area_name
        n = node_table[node_table.area_name == name]
        r = road_table[road_table.area_name == name]
        b = block_table[block_table.area_name == name]
        f = facility_table[facility_table.area_name == name] if not facility_table.empty else facility_table

        area_km2 = catchment_area.get(name, np.nan)
        road_km = r["length_m"].sum() / 1000 if len(r) else 0.0
        node_count = len(n)

        row = {
            "area_name": name,
            "catchment_km2": area_km2,
            "road_length_km": road_km,
            "road_density_km_km2": (
                road_km / area_km2
                if pd.notna(area_km2) and area_km2 > 0
                else np.nan
            ),
            "network_nodes": node_count,

            # Corrected column references
            "intersections": int(n["intersection"].sum()) if node_count else 0,

            "intersection_density_km2": (
                int(n["intersection"].sum()) / area_km2
                if node_count and pd.notna(area_km2) and area_km2 > 0
                else np.nan
            ),

            "dead_ends": int(n["dead_end"].sum()) if node_count else 0,

            "dead_end_share": (
                float(n["dead_end"].mean()) if node_count else np.nan
            ),

            "blocks_analysed": len(b),

            "mean_block_circularity": (
                float(b["circularity"].mean()) if len(b) else np.nan
            ),

            "mapped_facility_count": len(f)
        }

        for group in FACILITY_GROUPS_PUBLIC:
            row[f"{group.lower()}_count"] = (
                int((f["facility_group"] == group).sum()) if len(f) else 0
            )

        centre_node = nearest_graph_node_safe(graph, place.geometry)

        for group, distances in distance_maps.items():
            d = distances.get(centre_node, np.nan) if centre_node is not None else np.nan
            row[f"network_km_to_{group.lower()}"] = (
                d / 1000 if pd.notna(d) else np.nan
            )

        rows.append(row)

    result = pd.DataFrame(rows)


    # Transparent relative scores; these compare only the areas in this run.
    result["road_density_score"] = percentile_rank(result.road_density_km_km2)
    result["intersection_score"] = percentile_rank(result.intersection_density_km2)
    result["dead_end_score"] = percentile_rank(result.dead_end_share, False)
    result["connectivity_score"] = result[
        ["road_density_score", "intersection_score", "dead_end_score"]
    ].mean(axis=1).round(1)

    result["facility_density_per_km2"] = (
        result.mapped_facility_count / result.catchment_km2.replace(0, np.nan)
    )
    result["facility_density_score"] = percentile_rank(result.facility_density_per_km2)

    access_columns = [
        c for c in result.columns if c.startswith("network_km_to_")
    ]
    if access_columns:
        result["mean_network_access_km"] = result[access_columns].mean(axis=1)
        result["access_score"] = percentile_rank(
            result.mean_network_access_km, higher_is_better=False
        )
    else:
        result["mean_network_access_km"] = np.nan
        result["access_score"] = np.nan

    # The access score defaults to neutral if no service categories could be measured.
    access_component = result.access_score.fillna(50)
    result["infrastructure_priority_score"] = (
        (100 - result.connectivity_score) * 0.45
        + (100 - result.facility_density_score.fillna(50)) * 0.25
        + (100 - access_component) * 0.30
    ).round(1)
    result["priority_band"] = pd.cut(
        result.infrastructure_priority_score,
        [-0.01, 33, 66, 100],
        labels=["Lower review priority", "Medium review priority", "Higher review priority"]
    ).astype(str)
    result["connectivity_band"] = pd.cut(
        result.connectivity_score,
        [-0.01, 33, 66, 100],
        labels=["Lower relative connectivity", "Moderate relative connectivity", "Higher relative connectivity"]
    ).astype(str)
    result["interpretation_note"] = (
        "Exploratory OSM-based relative estimate; locality boundary is approximate."
    )
    return result, node_table, road_table, block_table, facility_table


def screen_candidate_road_links(graph, nodes):
    """
    Screen pairs of dead-end nodes in different connected components.
    Straight-line links are conceptual prompts for field investigation only.
    """
    section("STEP 8: SCREENING POTENTIAL ROAD CONNECTIONS")
    simple = nx.Graph(graph)
    components = list(nx.connected_components(simple))
    component_id = {node: i for i, comp in enumerate(components) for node in comp}
    degree = dict(simple.degree())
    dead = [n for n, d in degree.items() if d == 1 and n in nodes.index]
    if len(dead) < 2:
        return gpd.GeoDataFrame(
            columns=["candidate_id", "length_m", "reason", "geometry"],
            geometry="geometry", crs=METRIC
        )

    xy = np.array([[nodes.loc[n].geometry.x, nodes.loc[n].geometry.y] for n in dead])
    tree = cKDTree(xy)
    pairs = tree.query_pairs(r=850)
    options = []
    for i, j in pairs:
        n1, n2 = dead[i], dead[j]
        if component_id.get(n1) == component_id.get(n2):
            continue
        dist = float(np.linalg.norm(xy[i] - xy[j]))
        if 80 <= dist <= 850:
            options.append((dist, LineString([xy[i], xy[j]])))
    options.sort(key=lambda x: x[0])
    selected = []
    for dist, line in options:
        midpoint = line.interpolate(0.5, normalized=True)
        if all(midpoint.distance(x[1].interpolate(0.5, normalized=True)) > 120 for x in selected):
            selected.append((dist, line))
        if len(selected) >= 80:
            break
    records = [{
        "candidate_id": i + 1,
        "length_m": dist,
        "reason": "Potential short link between separate mapped road-network components",
        "geometry": line
    } for i, (dist, line) in enumerate(selected)]
    print("Conceptual candidate links:", len(records))
    return gpd.GeoDataFrame(records, geometry="geometry", crs=METRIC)


def generate_public_insights(area_df, stats, facilities, candidates):
    insights = []
    valid = area_df.dropna(subset=["connectivity_score"])
    if len(valid):
        weakest = valid.nsmallest(min(3, len(valid)), "connectivity_score")
        names = ", ".join(
            f"{r.area_name} ({r.connectivity_score:.0f}/100)"
            for r in weakest.itertuples()
        )
        insights.append({
            "title": "Areas with weaker relative road connectivity",
            "finding": f"{names} have the lowest connectivity scores among the named areas.",
            "meaning": "The score combines road density, intersection density and dead-end share. It is a relative comparison, not an official grade.",
            "action": "Inspect street continuity and possible missing links on the map; verify findings on the ground."
        })

        priority = valid.nlargest(min(5, len(valid)), "infrastructure_priority_score")
        names = ", ".join(
            f"{r.area_name} ({r.infrastructure_priority_score:.0f}/100)"
            for r in priority.itertuples()
        )
        insights.append({
            "title": "Potential infrastructure review priorities",
            "finding": f"{names} rank highest in the screening index.",
            "meaning": "The index combines weaker connectivity, fewer mapped facilities per area and longer network access distances.",
            "action": "Use this as a shortlist for field checks and public consultation, not as an automatic construction decision."
        })

        access_cols = [c for c in area_df.columns if c.startswith("network_km_to_")]
        for col in access_cols:
            sub = area_df.dropna(subset=[col])
            if len(sub):
                worst = sub.loc[sub[col].idxmax()]
                insights.append({
                    "title": f"Longer access to {col.replace('network_km_to_', '').replace('_', ' ')}",
                    "finding": f"{worst.area_name} has the longest network distance from its locality centre to the nearest mapped facility in this category ({worst[col]:.1f} km).",
                    "meaning": "This is a drivable-network distance from one centre point, not resident-level travel time or actual service availability.",
                    "action": "Check additional facilities, pedestrian access, population and service capacity."
                })

    if facilities.empty:
        insights.append({
            "title": "Public facility data unavailable",
            "finding": "The run did not retrieve usable facility locations.",
            "meaning": "Facility gaps and access comparisons cannot be assessed in this run.",
            "action": "Retry the facility download or use a verified local facility dataset."
        })
    else:
        insights.append({
            "title": "Public facility coverage",
            "finding": f"{len(facilities):,} public-facility objects were found in OpenStreetMap.",
            "meaning": "OSM facility counts may be incomplete or outdated and do not measure capacity, quality, opening hours or population demand.",
            "action": "Verify important facilities with official records or local field checks."
        })

    if candidates.empty:
        finding = "No clear short links between separate mapped road-network components were detected by this screening method."
    else:
        finding = f"{len(candidates)} conceptual links between separate mapped road-network components were identified."
    insights.append({
        "title": "Where could road connections be investigated?",
        "finding": finding,
        "meaning": "The candidate lines are straight-line concepts, not surveyed alignments or feasible road projects.",
        "action": "Check land ownership, buildings, waterways, drainage, terrain, environmental impacts and construction cost before considering any proposal."
    })
    insights.append({
        "title": "Areas potentially underserved by facilities",
        "finding": "The locality table flags areas with relatively low mapped facility density and longer road-network access distances.",
        "meaning": "Without population and facility-capacity data, the project cannot prove that residents are underserved.",
        "action": "Add population estimates, facility capacity and service-quality data before making stronger claims."
    })
    insights.append({
        "title": "Infrastructure interpretation",
        "finding": f"{stats['blocks_analysed']:,} interior road-enclosed blocks were included in the circularity analysis.",
        "meaning": "Block circularity describes block shape. It does not directly measure road condition, congestion, safety or liveability.",
        "action": "Interpret it alongside connectivity, accessibility, facilities, drainage and field observations."
    })
    return insights


def create_public_dashboard(boundary, roads, blocks, points, facilities,
                            candidates, area_df, stats, insights):
    section("STEP 9: GENERATING PUBLIC-FACING HTML DASHBOARD")
    roads_map = roads
    if len(roads_map) > 16000:
        roads_map = roads_map.iloc[::math.ceil(len(roads_map) / 16000)].copy()

    data = {
        "boundary": make_geojson(boundary, ["study_area"]),
        "roads": make_geojson(roads_map, ["road_id", "road_name", "road_type", "length_m"], 5),
        "blocks": make_geojson(blocks, ["block_id", "area_ha", "circularity", "edge_block"], 2),
        "localities": make_geojson(points, ["area_name", "display_address"]),
        "facilities": make_geojson(facilities, ["facility_name", "facility_type", "facility_group"]),
        "candidates": make_geojson(candidates, ["candidate_id", "length_m", "reason"]),
        "insights": insights
    }
    payload = json_dump(data)

    cards = [
        ("Mapped roads", f"{stats['total_road_length_km']:,.1f} km", "OpenStreetMap road network"),
        ("Intersections", f"{stats['intersections']:,}", "Nodes with 3+ road connections"),
        ("Dead ends", f"{stats['dead_ends']:,}", "Nodes with one road connection"),
        ("Blocks analysed", f"{stats['blocks_analysed']:,}", "Interior road-enclosed blocks"),
        ("Mapped facilities", f"{len(facilities):,}", "OSM objects, not verified capacity"),
        ("Named localities", str(len(points)), "Approximate locality catchments")
    ]
    card_html = "".join(
        f'<article class="kpi"><span>{html.escape(a)}</span><b>{html.escape(b)}</b><small>{html.escape(c)}</small></article>'
        for a, b, c in cards
    )

    insight_html = "".join(
        f'<article class="insight"><h3>{html.escape(x["title"])}</h3>'
        f'<p><b>Finding:</b> {html.escape(x["finding"])}</p>'
        f'<p><b>Meaning:</b> {html.escape(x["meaning"])}</p>'
        f'<p><b>Next step:</b> {html.escape(x["action"])}</p></article>'
        for x in insights
    )

    def val(v, digits=1):
        return "N/A" if pd.isna(v) else f"{v:,.{digits}f}"

    table = ""
    for r in area_df.sort_values("infrastructure_priority_score", ascending=False).itertuples():
        table += (
            f"<tr><td><b>{html.escape(r.area_name)}</b></td>"
            f"<td>{val(r.connectivity_score, 0)}</td>"
            f"<td>{val(r.mean_network_access_km, 1)}</td>"
            f"<td>{int(r.mapped_facility_count)}</td>"
            f"<td>{val(r.infrastructure_priority_score, 0)}</td>"
            f"<td>{html.escape(str(r.priority_band))}</td></tr>"
        )

    names = area_df.area_name.tolist()
    conn = [None if pd.isna(v) else float(v) for v in area_df.connectivity_score]
    priority = [None if pd.isna(v) else float(v) for v in area_df.infrastructure_priority_score]
    fac = [int(v) for v in area_df.mapped_facility_count]
    access = [None if pd.isna(v) else float(v) for v in area_df.mean_network_access_km]

    page = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chattogram Urban Intelligence</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:#192d45;font-family:Inter,"Segoe UI",Arial,sans-serif}
header{background:linear-gradient(120deg,#10243b,#245878);color:#fff;padding:36px 5%}
.eyebrow{font-size:11px;letter-spacing:2px;color:#b7d0e3;font-weight:bold}
h1{font-size:clamp(30px,5vw,48px);margin:12px 0;letter-spacing:-1.5px}
header p{max-width:900px;color:#d7e4ef;line-height:1.7;font-size:15px}
.stamp{font-size:11px;color:#c5d6e4}main{max-width:1450px;margin:auto;padding:25px 4%}
section{margin:30px 0}.heading h2{font-size:23px;margin:0 0 7px}
.heading p{font-size:13px;color:#718197;line-height:1.6;margin:0 0 16px}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
.kpi,.panel,.chartbox,.insight{background:white;border:1px solid #e4eaf1;border-radius:14px;padding:19px;min-width:0;box-shadow:0 3px 12px #19314a08}
.kpi span{display:block;font-size:12px;color:#718197;font-weight:650}.kpi b{display:block;font-size:clamp(23px,3vw,32px);margin:12px 0 6px}.kpi small{font-size:11px;color:#718197}
#map{height:590px;border-radius:10px}.two,.insights{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px}
.chart{height:350px;width:100%}.chartbox h3,.insight h3{font-size:15px;margin:0 0 7px}
.chartbox p,.insight p{font-size:12px;color:#718197;line-height:1.6}
.tablewrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:12px}
th,td{padding:12px 10px;border-bottom:1px solid #e7edf3;text-align:left;white-space:nowrap}
th{background:#f7f9fc;color:#687b91}.note{font-size:12px;color:#687b91;line-height:1.8}
.legend{font-size:11px;color:#687b91;margin-top:10px}footer{background:#14283f;color:#cbd8e5;text-align:center;padding:25px;font-size:11px}
@media(max-width:850px){.two,.insights{grid-template-columns:1fr}}@media(max-width:550px){.grid{grid-template-columns:1fr}#map{height:430px}}
</style></head><body>
<header><div class="eyebrow">PUBLIC URBAN DATA EXPLORER · BANGLADESH</div>
<h1>Chattogram Urban Intelligence</h1>
<p>Explore road connectivity, access to public facilities and potential infrastructure gaps across familiar areas of Chattogram. This platform turns mapped urban data into understandable neighbourhood insights.</p>
<div class="stamp">Generated __DATE__ · Exploratory analysis, not an official government assessment</div></header>
<main>
<section><div class="heading"><h2>Chattogram at a glance</h2><p>Key indicators from the mapped road network and public-facility dataset.</p></div><div class="grid">__CARDS__</div></section>
<section><div class="heading"><h2>Explore the city</h2><p>Use the layer selector on the map. Click a locality, facility, road block or proposed link for details.</p></div>
<div class="panel"><div id="map"></div><p class="note">Candidate links are conceptual screening lines, not surveyed or construction-ready routes.</p></div></section>
<section><div class="heading"><h2>What did the analysis discover?</h2><p>Automatically generated findings from this run.</p></div><div class="insights">__INSIGHTS__</div></section>
<section><div class="heading"><h2>Which localities need closer attention?</h2><p>Higher infrastructure priority scores indicate areas to investigate further, not a definitive planning verdict.</p></div>
<div class="panel"><div class="tablewrap"><table><thead><tr><th>Locality</th><th>Connectivity /100</th><th>Mean facility distance*</th><th>Mapped facilities</th><th>Priority /100</th><th>Priority band</th></tr></thead><tbody>__TABLE__</tbody></table></div>
<p class="note">*Mean network distance from the locality centre to available facility categories. This is not travel time or a resident-level accessibility measure.</p></div></section>
<section><div class="heading"><h2>Compare neighbourhoods</h2><p>Scores compare only the named locality catchments included in this run.</p></div>
<div class="two"><div class="chartbox"><h3>Relative road connectivity</h3><div id="conn" class="chart"></div></div>
<div class="chartbox"><h3>Infrastructure review priority</h3><div id="prio" class="chart"></div></div>
<div class="chartbox"><h3>Mapped public facilities</h3><div id="fac" class="chart"></div></div>
<div class="chartbox"><h3>Network distance to facilities</h3><div id="access" class="chart"></div></div></div></section>
<section><div class="heading"><h2>How to understand these results</h2></div><div class="panel note">
<b>Connectivity score:</b> relative combination of road density, intersection density and dead-end share.<br>
<b>Facility access:</b> shortest distance along the drivable road network from each locality centre to the nearest mapped facility in a category.<br>
<b>Potential service gap:</b> low mapped facility density or longer network distance. Population and facility capacity are not included, so this does not prove residents are underserved.<br>
<b>Infrastructure priority:</b> 45% weaker connectivity, 25% lower facility density and 30% longer facility access distance. Relative screening index, not an official standard.<br>
<b>Block circularity:</b> 4π × area ÷ perimeter². Describes the shape of road-enclosed blocks, not road quality.
</div></section>
<section><div class="heading"><h2>Important limitations</h2></div><div class="panel note"><ul>
<li>The study extent is an approximate rectangle, not the official City Corporation boundary.</li>
<li>Locality zones are nearest-centre catchments, not official neighbourhood boundaries.</li>
<li>OpenStreetMap may omit or contain outdated roads and facilities.</li>
<li>Facility counts do not measure capacity, quality, affordability, opening status or population demand.</li>
<li>Access distances use a drivable network and locality centres, not walking routes, traffic or travel time.</li>
<li>Candidate road links do not consider land ownership, buildings, terrain, waterways, drainage, environmental impact or cost.</li>
<li>Priority scores are relative and should be checked through field visits and community consultation.</li>
</ul></div></section>
<section><div class="heading"><h2>Download the data</h2></div><div class="panel note">
<a href="data/locality_indicators.csv">Locality indicators</a> ·
<a href="data/road_segments.csv">Road segments</a> ·
<a href="data/road_blocks.csv">Road blocks</a> ·
<a href="data/public_facilities.csv">Public facilities</a> ·
<a href="data/candidate_road_links.csv">Candidate links</a> ·
<a href="analysis/insights.json">Analysis and insights</a> ·
<a href="data/chittagong_urban_intelligence.gpkg">GIS GeoPackage</a>
</div></section></main>
<footer>CHATTOGRAM URBAN INTELLIGENCE · Python + OpenStreetMap<br>© OpenStreetMap contributors</footer>
<script>
const D=__DATA__, names=__NAMES__, conn=__CONN__, prio=__PRIO__, fac=__FAC__, access=__ACCESS__;
const map=L.map("map",{preferCanvas:true}).setView([22.34,91.82],12);
const base=L.tileLayer("https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png",{attribution:"© OpenStreetMap contributors © CARTO",subdomains:"abcd",maxZoom:20}).addTo(map);
L.control.scale().addTo(map);map.fitBounds([[22.20,91.72],[22.48,91.92]]);
const roads=L.geoJSON(D.roads,{style:{color:"#3e6685",weight:1,opacity:.7},onEachFeature:(f,l)=>l.bindTooltip(`${f.properties.road_name}<br>${f.properties.road_type}`)});
const blocks=L.geoJSON(D.blocks,{style:f=>({color:"#637487",weight:.5,fillColor:`hsl(${Math.max(0,Math.min(120,f.properties.circularity*120))},65%,43%)`,fillOpacity:.65}),onEachFeature:(f,l)=>l.bindPopup(`<b>Block ${f.properties.block_id}</b><br>Area: ${Number(f.properties.area_ha).toFixed(2)} ha<br>Circularity: ${Number(f.properties.circularity).toFixed(3)}`)});
const places=L.geoJSON(D.localities,{pointToLayer:(f,ll)=>L.circleMarker(ll,{radius:7,color:"#fff",weight:2,fillColor:"#dc7a26",fillOpacity:1}),onEachFeature:(f,l)=>l.bindPopup(`<b>${f.properties.area_name}</b><br>${f.properties.display_address}`)});
const facilities=L.geoJSON(D.facilities,{pointToLayer:(f,ll)=>L.circleMarker(ll,{radius:5,color:"#fff",weight:1,fillColor:"#159879",fillOpacity:.9}),onEachFeature:(f,l)=>l.bindPopup(`<b>${f.properties.facility_name}</b><br>${f.properties.facility_group}<br>${f.properties.facility_type}`)});
const candidates=L.geoJSON(D.candidates,{style:{color:"#d94841",weight:4,dashArray:"7 6"},onEachFeature:(f,l)=>l.bindPopup(`<b>Potential link ${f.properties.candidate_id}</b><br>Approx. length: ${Number(f.properties.length_m).toFixed(0)} m<br>Concept only; not a buildable route.`)});
L.control.layers({"Light basemap":base},{"Road network":roads,"Road blocks / circularity":blocks,"Locality centres":places,"Mapped public facilities":facilities,"Potential road connections":candidates},{collapsed:false}).addTo(map);
const layout={paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"rgba(0,0,0,0)",font:{family:"Segoe UI,Arial",color:"#52657a",size:11},margin:{l:125,r:15,t:15,b:50},xaxis:{gridcolor:"#edf1f5"},yaxis:{gridcolor:"#edf1f5",automargin:true}},cfg={responsive:true,displaylogo:false};
function chart(id,vals,title,color){const a=vals.map((v,i)=>({v,i})).filter(x=>x.v!==null&&Number.isFinite(x.v));if(!a.length){document.getElementById(id).innerHTML="<p class='note'>Not enough data.</p>";return;}Plotly.newPlot(id,[{x:a.map(x=>x.v),y:a.map(x=>names[x.i]),type:"bar",orientation:"h",marker:{color}}],{...layout,xaxis:{...layout.xaxis,title}},cfg);}
chart("conn",conn,"Relative score / 100","#2673a8");chart("prio",prio,"Screening priority / 100","#d97735");chart("fac",fac,"Mapped facility objects","#159879");chart("access",access,"Network distance (km)","#8064a2");
</script></body></html>"""

    stamp = datetime.now().strftime("%d %B %Y, %I:%M %p")
    page = (page.replace("__DATE__", html.escape(stamp))
                .replace("__CARDS__", card_html)
                .replace("__INSIGHTS__", insight_html)
                .replace("__TABLE__", table)
                .replace("__DATA__", payload)
                .replace("__NAMES__", json_dump(names))
                .replace("__CONN__", json_dump(conn))
                .replace("__PRIO__", json_dump(priority))
                .replace("__FAC__", json_dump(fac))
                .replace("__ACCESS__", json_dump(access)))
    HTML_FILE.write_text(page, encoding="utf-8")
    print("Dashboard saved:", HTML_FILE)


def export_public_outputs(boundary, roads, blocks, points, facilities,
                          candidates, area_df, stats, insights):
    section("STEP 10: EXPORTING TABLES AND GIS LAYERS")
    roads.drop(columns="geometry").to_csv(DATA / "road_segments.csv", index=False)
    blocks.drop(columns="geometry").to_csv(DATA / "road_blocks.csv", index=False)
    points.drop(columns="geometry").to_csv(DATA / "locality_centres.csv", index=False)
    area_df.to_csv(DATA / "locality_indicators.csv", index=False)
    if not facilities.empty:
        facilities.drop(columns="geometry").to_csv(DATA / "public_facilities.csv", index=False)
    else:
        pd.DataFrame(columns=["facility_name", "facility_type", "facility_group"]).to_csv(
            DATA / "public_facilities.csv", index=False
        )
    if not candidates.empty:
        candidates.drop(columns="geometry").to_csv(DATA / "candidate_road_links.csv", index=False)
    else:
        pd.DataFrame(columns=["candidate_id", "length_m", "reason"]).to_csv(
            DATA / "candidate_road_links.csv", index=False
        )
    pd.DataFrame([clean(stats)]).to_csv(DATA / "city_statistics.csv", index=False)
    (REPORTS / "insights.json").write_text(json_dump({
        "city_statistics": stats,
        "locality_indicators": area_df.to_dict("records"),
        "insights": insights
    }), encoding="utf-8")

    gpkg = DATA / "chittagong_urban_intelligence.gpkg"
    if gpkg.exists():
        gpkg.unlink()
    boundary.to_file(gpkg, layer="study_extent", driver="GPKG")
    roads.to_file(gpkg, layer="road_segments", driver="GPKG")
    blocks.to_file(gpkg, layer="road_blocks", driver="GPKG")
    points.to_file(gpkg, layer="locality_centres", driver="GPKG")
    if not facilities.empty:
        facilities.to_file(gpkg, layer="public_facilities", driver="GPKG")
    if not candidates.empty:
        candidates.to_file(gpkg, layer="candidate_road_links", driver="GPKG")
    print("Exports complete.")


def main():
    started = time.time()
    section("CHATTOGRAM URBAN INTELLIGENCE — START")
    boundary, area_km2 = make_boundary()
    graph, nodes, edges, study_polygon = get_network(boundary)
    roads = make_roads(edges, study_polygon)
    blocks = make_blocks(roads, study_polygon)
    points = find_localities()
    facilities = download_public_facilities(boundary.geometry.iloc[0])

    area_df, node_table, road_table, block_table, facility_table = calculate_public_area_indicators(
        graph, nodes, roads, blocks, facilities, points
    )
    candidates = screen_candidate_road_links(graph, nodes)
    stats = city_statistics(graph, nodes, roads, blocks, area_km2)
    insights = generate_public_insights(area_df, stats, facilities, candidates)

    print("\\nTOP AREAS FOR FURTHER INFRASTRUCTURE REVIEW:")
    for r in area_df.nlargest(min(10, len(area_df)), "infrastructure_priority_score").itertuples():
        print(f"  {r.area_name}: {r.infrastructure_priority_score:.1f}/100 | {r.priority_band}")

    create_public_dashboard(boundary, roads, blocks, points, facilities,
                             candidates, area_df, stats, insights)
    export_public_outputs(boundary, roads, blocks, points, facilities,
                          candidates, area_df, stats, insights)

    section("PROJECT COMPLETED")
    print("Dashboard:", HTML_FILE.resolve())
    print("Output folder:", OUT.resolve())
    print(f"Runtime: {(time.time() - started)/60:.1f} minutes")
    webbrowser.open(HTML_FILE.resolve().as_uri())


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped by user.")
        sys.exit(1)
    except Exception as exc:
        print("\\nPROJECT FAILED:", repr(exc))
        raise
