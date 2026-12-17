"""Offline London maps. Only aggregates and public infrastructure enter the browser."""
import json
from html import escape
from pathlib import Path

import folium
import h3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from branca.element import Element
from IPython.display import display
from matplotlib.patches import Patch

from .greater_london import MAP_DATA
from .mobility import area

DISTRICTS = json.loads((MAP_DATA / "districts.json").read_text())
BASE = json.loads((MAP_DATA / "basemap.json").read_text())
LEAFLET = MAP_DATA.parent / "leaflet"
EMPTY = "#c8d0d5"
TEAL = "#006c68"
ORANGE = "#bd4818"


def cycling_grid(network, parking):
    """Count all geocoded stations per window and inventory sites per intersecting cell."""
    grid = pd.DataFrame(index=pd.Index(DISTRICTS, name="h3_7"))
    for window in network.window.unique():
        stations = network[network.window == window]
        totals = stations.groupby("h3_7").agg(
            stations=("station", "size"), departures=("departures", "sum"),
            arrivals=("arrivals", "sum"), net=("net", "sum")
        )
        grid = grid.join(totals.add_prefix(window + "_"))
        assert grid[window + "_stations"].sum() == len(stations)
        assert grid[window + "_net"].sum() == stations.net.sum()

    site_cells = [h3.latlng_to_cell(p.lat, p.lon, 7) for p in parking.itertuples()]
    supply = parking.assign(h3_7=site_cells, unknown=parking.spaces.isna())
    inventory = supply.groupby("h3_7").agg(
        sites=("site", "size"), spaces=("spaces", "sum"), unknown=("unknown", "sum")
    )
    grid = grid.join(inventory).fillna(0).astype(int)
    assert grid.sites.sum() == len(parking) and grid.spaces.sum() == parking.spaces.sum()
    return grid


def cell_title(cell):
    label = area(cell)
    district = DISTRICTS[cell]
    return district if label == cell else f"{label} · {district}"


def taxi_layers(plan, shifts):
    """Use one colour scale for every shift. A zero value and missing activity differ."""
    layers = []
    for shift in shifts:
        data = plan[plan["shift"] == shift].set_index("h3_7")
        cells = {}
        for cell, row in data.iterrows():
            if row.checkins == 0:
                color, status = EMPTY, "No check-ins recorded"
            else:
                # Each threshold reached moves the cell up one colour band.
                level = sum(row.users >= cut for cut in (1, 5, 20, 50))
                color = ["#eee3c5", "#b4dce3", "#5bb6bc", "#137f87", "#054561"][level]
                status = f"{row.users} distinct users leaving the cell · {row.checkins} check-ins"
            details = (f"{status}<br>Cars · movement {row.Movement} / volume {row.Volume}"
                       f"<br>Original pilot · {row.pilot} movement cars")
            cells[cell] = [color, details, row.Movement, row.Volume, row.pilot]
        layers.append(dict(name=shift, cells=cells, points=[],
                           legend=[(EMPTY, "No records"), ("#eee3c5", "0"), ("#b4dce3", "1–4"),
                                   ("#5bb6bc", "5–19"), ("#137f87", "20–49"), ("#054561", "50+")],
                           unit="Users changing zone"))
    return layers


def cycle_layers(grid, network, parking, windows, anchors, radius):
    """Aggregate at city scale. Supply individual station and site data for closer zooms."""
    layers = []
    for window, (start, end) in windows.items():
        cells = {}
        stations_by_cell = network[network.window == window].groupby("h3_7")
        gross = stations_by_cell.imbalance.sum()
        for cell, values in grid.filter(like=window + "_").iterrows():
            stations, departures, arrivals, net = values
            color = EMPTY if not stations else TEAL if net < 0 else ORANGE if net > 0 else "#696a79"
            details = (f"{stations} stations · net {net:+,}<br>{departures:,} departures · {arrivals:,} returns"
                       if stations else "No matched station activity in this window")
            magnitude = int(gross.get(cell, 0))
            if stations:
                details += f"<br>Absolute station imbalance {magnitude:,}"
                if magnitude > abs(net):
                    details += " · opposing signs"
            cells[cell] = [color, details, magnitude]
        stations = network[network.window == window].sort_values("station")
        points = [[s.lat, s.lon, s.net, escape(s.station)] for s in stations.itertuples()]
        legend = [(TEAL, "More departures"), (ORANGE, "More returns")]
        if any(value[0] == "#696a79" for value in cells.values()):
            legend.append(("#696a79", "Balanced"))
        legend.append((EMPTY, "No matched activity"))
        layers.append(dict(name=f"{window} {start:02}–{end:02}", cells=cells, points=points,
                           unit="Net returns", legend=legend))
    cells = {}
    for cell, row in grid.iterrows():
        # Zero known spaces and no survey site have separate colours.
        level = sum(row.spaces >= cut for cut in (1, 100, 500, 1000))
        color = ["#ede5ca", "#c4dece", "#6db79f", "#198476", "#074939"][level] if row.sites else EMPTY
        details = (f"{row.sites} sites · {row.spaces:,} known spaces<br>Missing capacities · {row.unknown}"
                   if row.sites else "No site in this survey")
        cells[cell] = [color, details]
    points = [[round(p.lat, 6), round(p.lon, 6), None if pd.isna(p.spaces) else int(p.spaces),
               p.survey] for p in parking.itertuples()]
    layers.append(dict(name="Parking survey", cells=cells, points=points, parking=True,
                       circles=[[a.lat, a.lon, escape(a.station), radius] for a in anchors.itertuples()],
                       unit="Known spaces", legend=[(EMPTY, "No site"), ("#ede5ca", "0"),
                       ("#c4dece", "1–99"), ("#6db79f", "100–499"), ("#198476", "500–999"),
                       ("#074939", "1,000+")]))
    return layers


def preview(layer, output):
    """A native notebook PNG using the same Web Mercator image, grid and colour key."""
    def mercator(lat):
        return np.degrees(np.arcsinh(np.tan(np.radians(lat))))

    (south, west), (north, east) = BASE["extent"]
    fig, axis = plt.subplots(figsize=(11, 7))
    axis.imshow(plt.imread(MAP_DATA / "london.png"), extent=[west, east, mercator(south), mercator(north)])
    for cell, (color, *_) in layer["cells"].items():
        lat, lon = zip(*h3.cell_to_boundary(cell))
        axis.fill(lon, mercator(lat), facecolor=color, alpha=.26 if color == EMPTY else .75,
                  edgecolor="#74828b" if color == EMPTY else "#f8fafc", linewidth=.48)
    # Draw symbols after all polygons so neighbouring cells cannot cover them.
    for cell, values in layer["cells"].items():
        lat, lon = h3.cell_to_latlng(cell)
        if len(values) == 5 and values[2]:
            axis.text(lon, mercator(lat), str(values[2]), ha="center", va="center",
                      fontsize=7, weight="bold", color="#122941",
                      bbox=dict(boxstyle="circle,pad=.15", fc="white", ec="none"))
        elif len(values) == 3 and values[2]:
            axis.scatter(lon, mercator(lat), s=values[2] / 170, color="#142839", zorder=3)
    for name in ["Harrow", "Uxbridge", "Croydon", "Enfield", "Romford", "Bromley", "Richmond"]:
        if name in BASE["labels"]:
            lat, lon = BASE["labels"][name]
            axis.text(lon, mercator(lat), name, ha="center", fontsize=9, color="#183246",
                      bbox=dict(boxstyle="round,pad=.2", fc="white", ec="none", alpha=.85))
    axis.set(xlim=(-.573, .39), ylim=(mercator(51.247), mercator(51.726)))
    axis.set_axis_off()
    note = "Numbers show movement cars" if not layer["points"] else "Dot area shows absolute station imbalance"
    axis.set_title(f"Greater London   /   {layer['name']}   ·   {layer['unit']}   ·   {note}", loc="left", pad=10)
    handles = [Patch(color=color, label=label) for color, label in layer["legend"]]
    axis.legend(handles=handles, ncol=len(handles), loc="upper center", bbox_to_anchor=(.5, 0),
                frameon=False, fontsize=9)
    axis.text(.01, .01, "OpenFreeMap · © OpenMapTiles · © OpenStreetMap contributors · GLA boundaries",
              transform=axis.transAxes, fontsize=7, color="#354861", backgroundcolor="white")
    fig.savefig(output, dpi=145, bbox_inches="tight")
    plt.show()


def literal(content):
    """Keep JavaScript, CSS and labels out of the Folium template parser."""
    block = Element("{{ this.content | safe }}")
    block.content = content
    return block


def show_map(layers, output, title, taxi=False):
    """Embed the basemap, Leaflet runtime and data in one offline HTML file and notebook frame."""
    assert all(set(layer["cells"]) == set(DISTRICTS) for layer in layers)
    shapes = {}
    for cell in DISTRICTS:
        ring = [[round(lat, 6), round(lon, 6)] for lat, lon in h3.cell_to_boundary(cell)]
        shapes[cell] = [cell_title(cell), ring, h3.cell_to_latlng(cell)]
    payload = dict(title=title, taxi=taxi, layers=layers, shapes=shapes, labels=BASE["labels"])
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")

    city = folium.Map(location=[51.49, -.09], tiles=None, zoom_start=10, zoom_snap=.1,
                      min_zoom=8, max_zoom=16, attribution_control=False, prefer_canvas=True)
    # Loading a remote tile or script in a VS Code iframe can leave a blank map.
    city.default_js = []
    city.default_css = []
    folium.raster_layers.ImageOverlay(str(MAP_DATA / "london.png"), bounds=BASE["extent"],
                                      interactive=False, class_name="street-map").add_to(city)
    root = city.get_root()
    css = (LEAFLET / "leaflet.css").read_text()
    js = (LEAFLET / "leaflet.js").read_text().split("//# sourceMappingURL")[0]
    licence = (LEAFLET / "LICENSE").read_text()
    root.header.add_child(literal(f"<title>{escape(title)}</title><style>{css}</style>"))
    root.header.add_child(literal(f"<script>/*{licence}*/\n{js}</script>"))
    template = Path(__file__).with_name("london_map.html").read_text()
    root.html.add_child(literal(template.replace("MAP_VARIABLE", city.get_name())))
    root.html.add_child(literal(f'<script id="payload" type="application/json">{data}</script>'))
    document = root.render()
    output.write_text(document, encoding="utf-8")
    frame = (f'<iframe title="{escape(title)}" width="100%" height="660" style="border:0" '
                 f'srcdoc="{escape(document, quote=True)}"></iframe>')
    display({"text/html": frame}, raw=True)
