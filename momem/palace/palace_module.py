"""
========
palace_module
========

The Palace (FEM) backend of the momem entity's Palace interface: the
setupEM/gds2palace EM-simulation workflow, driven from Python without the
GUIs, in four steps:

1. `make_simcfg`  - with the klayout_em_export salt package, imported
   in-process from $VIRTUOSO_DIR/.klayout/salt/klayout_em_export (the klayout
   Python bindings, pya, provide the layout database): writes an EM region
   around the layout (a margin to all directions) and an EM port on each
   named pin (a net label drawn on the layout metal; an in-plane pin always
   gets a feed stub of its metal drawn from the pin's direction, and the
   port bridges the slit between the metal and the stub - drawn to the
   setup and export GDS only), then runs the package's EM export:
   <gds>_em.gds with <gds>_em.simcfg and <gds>_em_portmap.json next to the
   layout. The .simcfg is the model that setupEM - and this module - simulate.
2. `run_palace`   - opens the .simcfg in setupEM (headless), runs the Create
   Model step (reads the GDS, writes the mesh and the Palace config), writes
   the parameterized frequency range (properties `fmin`, `fmax`, `nfreq`,
   `fsweeptype`) into the Palace config, and runs the solver (run_palace +
   combine_snp, the setupEM "Run Palace" chain). The results are Touchstone
   files in palace_model/<model>_data/output/<model>/ next to the .simcfg.
3. `show`         - opens setupEM's result viewer (resultViewer) on the best
   result file, or setupEM with the model when there is no result file.
4. `make_netlist` - the circuit wrapper netlist from the EM results (the
   package's tools/spice_wrapper.py): the EM model with the PDK device
   models at the ports (ngspice, vacask or spectre), written next to the
   .sNp and copied into the destination folder.

The momem palace interface (momem.palace.palace) is the normal entry point
from a testbench; this module is also usable directly:

    from momem.palace.palace_module import palace_module
    sim = palace_module()
    sim.gdsfile  = 'my_layout.gds'
    sim.pins     = ['rf_in', 'rf_out']
    sim.pin_dirs = ['-X', 'X']
    sim.stackup  = 'pdk_FEM_stackup.xml'   # the FEM stackup XML of the PDK
    sim.outdir   = 'em_results'
    sim.make_simcfg()
    sim.fmin, sim.fmax, sim.nfreq = 1e9, 10e9, 101
    sim.run_palace()
    sim.show()
    sim.circuit = 'ngspice'
    sim.make_netlist()

Initially written by Miikka Mäki miikka.maki@aalto.fi, 2026.
Ported into the momem entity from the em_methods entity, 2026.
Palace EM-simulation workflow built on the klayout_em_export/setupEM tools.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time

import pdb # keep for debugging

_THESDKROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                            '..', '..', '..', 'thesdk'))
for _candidate in (_THESDKROOT,
                   os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                 '..', '..', 'thesdk'))):
    if os.path.isdir(_candidate) and _candidate not in sys.path:
        sys.path.append(_candidate)

from thesdk import *

# Valid EM port directions: X, -X, Y, -Y make an in-plane port (the sign sets
# the polarity and the side the feed stub is drawn on), Z, -Z make a via port
# to the next metal. An in-plane port always gets a feed stub of its metal
# drawn from the incoming side, and bridges the slit between the metal and
# the stub (setup/export GDS only).
DIRECTIONS = ("X", "-X", "Y", "-Y", "Z", "-Z")

# Circuit simulators of the wrapper netlist (the package's spice_wrapper.py also
# writes Xyce netlists, but the entity only drives these three).
SPICE_SIMULATORS = ("ngspice", "vacask", "spectre")


def _plugin_python_path(plugin=""):
    """The importable python folder of the klayout_em_export salt package: the
    argument, else $VIRTUOSO_DIR/.klayout/salt/klayout_em_export."""
    base = plugin or os.environ.get("KLAYOUT_EM_EXPORT_PLUGIN") \
        or os.path.join(os.environ.get("VIRTUOSO_DIR", ""), ".klayout", "salt",
                        "klayout_em_export")
    if os.path.isdir(os.path.join(base, "klayout_em_export")):
        return base                                # a folder that has the package
    python = os.path.join(base, "python")
    if os.path.isdir(os.path.join(python, "klayout_em_export")):
        return python                              # the salt package folder
    if os.path.isfile(os.path.join(base, "cli.py")):
        return os.path.dirname(base)               # the package folder itself
    raise FileNotFoundError(
        f"klayout_em_export not found at {base} (the code should be in "
        "$VIRTUOSO_DIR/.klayout/salt/klayout_em_export)")


def _use_plugin(plugin=""):
    """Make the klayout_em_export package importable (returns the path used)."""
    path = _plugin_python_path(plugin)
    if path not in sys.path:
        sys.path.insert(0, path)
    return path


def _plugin_root(plugin=""):
    """The klayout_em_export package folder that has tools/ (spice_wrapper.py), derived
    from the importable python folder, whatever layout the package was installed in."""
    python_path = _plugin_python_path(plugin)
    package = os.path.join(python_path, "klayout_em_export")
    for candidate in (os.path.dirname(python_path), package, os.path.dirname(package)):
        if os.path.isfile(os.path.join(candidate, "tools", "spice_wrapper.py")):
            return candidate
    raise FileNotFoundError(
        f"the klayout_em_export package's tools/spice_wrapper.py not found around {python_path}")


def _export_paths(self, outdir):
    """(setup_gds, export_gds) of make_simcfg: the `setup_gds`/`export_gds` properties
    when set, else <gds>_em_setup.gds and <gds>_em.gds in the output directory (the
    export's .simcfg and _portmap.json are written next to the export .gds; the
    simulation data lands in <outdir>/palace_model/<model>_data next to the .simcfg)."""
    base = os.path.splitext(os.path.abspath(os.path.expanduser(self.gdsfile)))[0]
    if self.setup_gds and self.export_gds:
        return self.setup_gds, self.export_gds
    folder = os.path.abspath(os.path.expanduser(outdir)) if outdir else os.path.dirname(base)
    if outdir:
        os.makedirs(folder, exist_ok=True)
    stem = os.path.basename(base)
    return (self.setup_gds or os.path.join(folder, stem + "_em_setup.gds"),
            self.export_gds or os.path.join(folder, stem + "_em.gds"))


def _pdk_path():
    """The PDK folder $PDK_ROOT/$PDK (the open_pdks convention, e.g.
    PDK_ROOT=/usr/local/share/pdk, PDK=<pdk-name>): for the device cells of the export
    and the model libraries of the wrapper netlist. An error when the environment
    variables are not set, or the folder is not a directory."""
    pdk_root = os.environ.get("PDK_ROOT", "")
    pdk = os.environ.get("PDK", "")
    if not (pdk_root and pdk):
        raise RuntimeError(
            "no PDK: set the PDK_ROOT and PDK environment variables (the open_pdks "
            "convention, e.g. export PDK_ROOT=/usr/local/share/pdk PDK=<pdk-name>)")
    pdk_dir = os.path.join(pdk_root, pdk)
    if not os.path.isdir(pdk_dir):
        raise FileNotFoundError(
            f"no PDK: $PDK_ROOT/$PDK = {pdk_dir} is not a directory "
            f"(PDK_ROOT={pdk_root!r}, PDK={pdk!r})")
    return pdk_dir


def _point_um(layout, point):
    return [round(point.x * layout.dbu, 4), round(point.y * layout.dbu, 4)]


def _labels_in_subcells(layout, cell, metal_keys, name):
    """(text, Point in dbu, key) of the texts named name inside subcells, on the metals'
    layer numbers, any datatype. net_labels() reads the top cell only (texts in subcells
    are device pin names)."""
    import pya
    from klayout_em_export.stackup import split_key
    by_number = {}
    for key in metal_keys:
        by_number.setdefault(split_key(key)[0], []).append(key)
    found = []
    for li in layout.layer_indexes():
        info = layout.get_info(li)
        if info.layer not in by_number:
            continue
        it = cell.begin_shapes_rec(li)
        while not it.at_end():
            shape = it.shape()
            if shape.is_text() and shape.text.string.strip() == name:
                for key in by_number[info.layer]:
                    found.append((name, it.trans() * pya.Point(shape.text.x, shape.text.y), key))
            it.next()
    return found

def _via_port(layout, cell, stackup, name, point, metal, polygon, z0, direction="Z"):
    """(Box, PortSettings, metals at the port, note) of the EM Port tool's via port on
    this metal: of the metal's edges nearest to the label point, one where a second
    metal touches (the port's other end)."""
    from klayout_em_export.locate import metals_at, via_layers
    from klayout_em_export.ports import PortSettings
    edges = []
    for edge in polygon.each_edge():
        if edge.p1.x == edge.p2.x or edge.p1.y == edge.p2.y:
            edges.append((edge.distance_abs(point), edge.bbox()))      # bbox is a value: no dangling ref
    if not edges:
        raise ValueError(f"{name}: the {metal} at the label has no manhattan edge for a via port")
    edges.sort(key=lambda item: item[0])
    for _distance, box in edges:
        here = metals_at(layout, cell, stackup, box)
        frm, to = via_layers(here, metal)
        if to:
            return box, PortSettings(direction, frm, to, z0=z0), here, ""
    box = edges[0][1]
    here = metals_at(layout, cell, stackup, box)
    frm, to = via_layers(here, metal)
    return box, PortSettings(direction, frm, to, z0=z0), here, (
        "no other metal touches any edge of this metal near the label: the port has no other end "
        "(no ground plane below? move the label, or mark the ground and use an in-plane port)")


def _stub_feed_port(layout, cell, stackup, key, polygon, point, metal, direction, region,
                    gap_um=2.0):
    """(Box, note) of an in-plane port, always fed by a drawn metal stub - the layout
    is not searched for an existing gap to bridge (that can bridge cuts between
    unrelated metals, or drop the port on the label): a stub of the same metal is
    drawn from the
    incoming direction - the side the sign of `direction` points to - with its near
    edge `gap_um` off the edge of the metal nearest to the label that faces that side,
    and the port bridges the slit between the metal and the stub. The stub spans the
    extent of that edge and reaches to the EM region (`region`), stopping short of
    other metal of the layer in its way (it must not short another net), and is drawn
    into the setup layout only: it goes out with the setup GDS and the EM export, the
    input layout file is not touched. Raises RequestError when no edge of the metal
    faces the direction, or when there is no room for the stub."""
    import pya
    from klayout_em_export import cli
    from klayout_em_export.locate import _region
    from klayout_em_export.stackup import split_key
    error = cli.RequestError
    horizontal = direction.upper().endswith("X")
    positive = not direction.startswith("-")
    gap = max(int(round(gap_um / layout.dbu)), 1)

    # the edge of the metal nearest to the label that faces the incoming direction
    best = None
    for edge in polygon.each_edge():
        straight = (edge.p1.x == edge.p2.x) if horizontal else (edge.p1.y == edge.p2.y)
        if not straight:                       # perpendicular to the port direction
            continue
        coord, ref = (edge.p1.x, point.x) if horizontal else (edge.p1.y, point.y)
        on_side = coord >= ref if positive else coord <= ref
        if not on_side:                        # not on the incoming side of the label
            continue
        sign = 1 if positive else -1
        if horizontal:
            candidate = pya.Point(edge.p1.x + sign, (edge.p1.y + edge.p2.y) // 2)
        else:
            candidate = pya.Point((edge.p1.x + edge.p2.x) // 2, edge.p1.y + sign)
        if polygon.inside(candidate):
            continue                           # not outward of this shape (a notch)
        found = (edge.distance_abs(point), edge.dup())
        if best is None or found[0] < best[0]:
            best = found
    if best is None:
        raise error(
            f"no edge of the {metal} at the label faces {direction}, so no feed stub can "
            "be drawn for an in-plane port: put the label at a cut of the metal, or give "
            "the pin a Z direction for a via port to the metal below")
    edge = best[1]

    # the stub: `gap` off the edge, spanning the edge's extent, out to the EM region
    if horizontal:
        edge_coord = edge.p1.x
        span = sorted((edge.p1.y, edge.p2.y))
        near = edge_coord + gap if positive else edge_coord - gap
        far = region.right if positive else region.left

        def stub(length):
            return (pya.Box(near, span[0], near + length, span[1]) if positive else
                    pya.Box(near - length, span[0], near, span[1]))
        port_box = pya.Box(min(edge_coord, near), span[0], max(edge_coord, near), span[1])
        near_inside = region.left <= near <= region.right
    else:
        edge_coord = edge.p1.y
        span = sorted((edge.p1.x, edge.p2.x))
        near = edge_coord + gap if positive else edge_coord - gap
        far = region.top if positive else region.bottom

        def stub(length):
            return (pya.Box(span[0], near, span[1], near + length) if positive else
                    pya.Box(span[0], near - length, span[1], near))
        port_box = pya.Box(span[0], min(edge_coord, near), span[1], max(edge_coord, near))
        near_inside = region.bottom <= near <= region.top
    if not near_inside:                        # the slit itself would fall out of the region
        raise error(f"the slit of a {direction} port at the label falls outside the EM "
                    "region - increase the margin")
    length = abs(far - near)
    if length <= 0:
        raise error(f"no room for a feed stub of the {metal} toward {direction} at the "
                    "label - increase the margin")
    minimum = max(gap, 2)                      # at least as long as the slit is wide
    while True:
        if _region(layout, cell, stackup, key, stub(length)).is_empty():
            break                              # no other metal of the layer in the way
        length //= 2
        if length < minimum:
            raise error(f"no room for a feed stub of the {metal} toward {direction} at "
                        "the label (other metal of the layer is in the way): draw the "
                        "pad and a slit for the port yourself, or give the pin a Z "
                        "direction for a via port to the metal below")

    # draw the stub on the metal's layer (number and datatype of the stackup key)
    parts = split_key(key)
    layer_index = None
    for li in layout.layer_indexes():
        info = layout.get_info(li)
        if info.layer != parts[0]:
            continue
        if len(parts) > 1 and info.datatype != parts[1]:
            continue
        layer_index = li
        break
    if layer_index is None:                    # a key without datatype: any such layer
        for li in layout.layer_indexes():
            if layout.get_info(li).layer == parts[0]:
                layer_index = li
                break
    if layer_index is None:
        raise error(f"no layout layer found for the {metal} of the label - the feed "
                    "stub cannot be drawn")
    cell.shapes(layer_index).insert(stub(length))
    note = (f"a feed stub of the {metal} was drawn on the {direction} side, {gap_um:g} um "
            f"off the metal edge {best[0] * layout.dbu:g} um from the label, and the port "
            "bridges the slit between the metal and the stub (the stub goes out with the "
            "setup and export GDS)")
    return port_box, note


def build_em_setup(request):
    """Add the region and the ports, write the setup layout, and run the plug-in's EM
    export. Every in-plane port is fed by a drawn stub: a slit of the pin's metal is
    added from the pin's direction, and the port bridges the slit between the metal
    and the stub (the stub is written with the setup and export GDS only). Returns
    the result dict for the entity (nets, paths, export checks)."""
    try:
        import pya
    except ImportError as error:
        raise ImportError(f"the klayout Python bindings (pya) are needed: {error}") from None
    _use_plugin(request.get("plugin", ""))
    from klayout_em_export import cli
    from klayout_em_export.connectivity import net_labels
    from klayout_em_export.devices import mark_replaced, replace
    from klayout_em_export.layers import polygon_at
    from klayout_em_export.locate import drawn_metals
    from klayout_em_export.pipeline import (EM_REGION, NoUndo, export_checks, export_em,
                                            layout_devices, region_ports)
    from klayout_em_export.ports import PortSettings

    RequestError = cli.RequestError
    layout, cell = cli.open_layout(request)
    try:
        stackup = cli.stackup_of(request, layout)
    except RequestError as error:
        raise RequestError(f"{error} - give the stackup XML (the FEM stackup XML of "
                           "the PDK, as shipped with setupEM)") from None
    technology, _reason = cli.technology_of(request, layout)
    metals = drawn_metals(stackup)                     # [(name, key)] top to bottom
    metal_keys = [key for _name, key in metals]
    label_datatypes = getattr(technology, "NET_LABEL_DATATYPES", None)

    pins = list(request["pins"])
    if len({name.casefold() for name in pins}) != len(pins):
        raise RequestError("two or more pins are the same name")
    directions = request.get("pin_dirs") or ["X"] * len(pins)
    if len(directions) != len(pins):
        raise RequestError(f"{len(pins)} pins, but {len(directions)} directions - give one "
                           "direction per pin, in the same order")
    for name, direction in zip(pins, directions):
        if direction not in DIRECTIONS:
            raise RequestError(f"{name}: direction {direction!r} is not one of "
                               "X, -X, Y, -Y, Z, -Z")

    top_labels = net_labels(layout, cell, set(metal_keys), label_datatypes)
    any_labels = net_labels(layout, cell, set(metal_keys), None)

    def labels_of(name):
        """([(text, Point, key)], note) of the label that names this net: exact, then
        case-insensitively, then inside a subcell."""
        found = [item for item in top_labels if item[0] == name]
        if found:
            return found, ""
        found = [item for item in any_labels if item[0] == name]
        if found:
            return found, ""
        folded = [item for item in any_labels if item[0].casefold() == name.casefold()]
        if folded:
            return folded, f"matched case-insensitively ({folded[0][0]!r})"
        deep = _labels_in_subcells(layout, cell, metal_keys, name)
        if deep:
            return deep, "found inside a subcell, at its placed position"
        available = sorted({item[0] for item in any_labels})
        raise RequestError(f"no net label {name!r} on a metal of the stackup "
                           f"(labels found: {', '.join(available) or 'none'})")

    z0 = float(request.get("z0", 50.0))
    margin = float(request.get("margin", 50.0))
    feed_gap = float(request.get("feed_gap", 2.0))     # slit of a drawn feed stub, um
    margin_dbu = int(round(margin / layout.dbu))
    bb = cell.bbox()
    region = pya.Box(bb.left - margin_dbu, bb.bottom - margin_dbu,
                     bb.right + margin_dbu, bb.top + margin_dbu)
    cell.shapes(layout.layer(*EM_REGION)).clear()
    cell.shapes(layout.layer(*EM_REGION)).insert(region)
    region_dbox = region.to_dtype(layout.dbu)

    devices, unknown = layout_devices(layout, cell, stackup, technology)
    region_devices = [d for d in devices if d.bbox.overlaps(region)]
    if region_devices and not request.get("keep_devices"):
        replace(NoUndo(), cell, stackup, region_devices, include_resistors=True)
        mark_replaced(layout, cell, devices)     # refresh .replaced and the terminal port numbers

    nets = {}
    for name, direction in zip(pins, directions):
        matches, note = labels_of(name)
        if len({(item[1].x, item[1].y) for item in matches}) > 1:
            note = " ".join(x for x in (note, f"{len(matches)} labels of this name, the first is used") if x)
        text, point, _key = matches[0]
        metal = next(((name_, key_, poly) for name_, key_ in metals
                      for poly in [polygon_at(layout, cell, stackup, key_, point)]
                      if poly is not None), None)
        if metal is None:
            raise RequestError(f"{name}: the label is not on any metal of the stackup "
                               "(move it onto the metal, or check the stackup)")
        metal_name, _key, polygon = metal
        if direction in ("Z", "-Z"):
            box, settings, here, port_note = _via_port(layout, cell, stackup, name, point,
                                                       metal_name, polygon, z0, direction)
        else:
            # an in-plane port is always fed by a drawn metal stub - the layout is not
            # searched for an existing gap to bridge (that put ports between unrelated
            # metals, or on top of the labels): a slit of the metal is drawn from the
            # incoming direction, `feed_gap` off the metal edge nearest to the label
            # that faces that side, and the port bridges the slit between the metal
            # and the stub
            box, port_note = _stub_feed_port(layout, cell, stackup, _key, polygon,
                                             point, metal_name, direction, region,
                                             feed_gap)
            settings = PortSettings(direction, target=metal_name, z0=z0)
            here = None
        added = cli._add_port(layout, cell, stackup, box, settings)
        nets[name] = {"name": text, "label_point_um": _point_um(layout, point), "metal": metal_name,
                      "metal_bbox_um": cli._dbox(layout, polygon.bbox()), "port": added["port"],
                      "port_layer": added["layer"], "settings": added["settings"],
                      "port_box_um": added["box"], "metals_at_port": here,
                      "problems": settings.problems([n for n, _k in metals])}
        if note or port_note:
            nets[name]["note"] = " ".join(x for x in (note, port_note) if x)

    setup_gds = request.get("setup_gds")
    if not setup_gds:
        raise RequestError("give 'setup_gds' (the layout to write with region and ports)")
    if os.path.abspath(setup_gds) == os.path.abspath(request["gds"]):
        raise RequestError("'setup_gds' is the input layout")
    layout.write(setup_gds)

    export = None
    if request.get("export", True):
        incomplete = [f"port {net['port']} ({net['settings']})"
                      for net in nets.values() if net["problems"]]
        if incomplete:
            raise RequestError(
                "no EM export: " + "; ".join(incomplete) + " - the port would be left out of the "
                ".simcfg, and the simulation would run without it. The layout with region and "
                "ports is written; re-run with the label at a cut of the metal (in-plane port), "
                "or with a Z direction (via port), or fix the port in the plug-in.")
        out_gds = request.get("export_gds")
        if not out_gds or not out_gds.lower().endswith(".gds"):
            raise RequestError("give 'export_gds' (the EM layout to export, .gds)")
        if os.path.abspath(out_gds) == os.path.abspath(request["gds"]):
            raise RequestError("'export_gds' is the layout itself")
        ports = region_ports(layout, cell, stackup, region_dbox)
        devices, unknown = layout_devices(layout, cell, stackup, technology)
        checks = export_checks(layout, cell, stackup, ports, devices, (), region_dbox)
        if checks["numbering_error"]:
            raise RequestError(checks["numbering_error"])
        result = export_em(layout, cell, stackup, out_gds, technology, box=region_dbox,
                           layout_file=request["gds"])
        result.pop("port_list")
        export = dict(result, checks=checks,
                      unknown_devices=[{"cell": n, "count": c} for n, c in unknown])
    return {"nets": nets, "region_um": cli._dbox(layout, region), "margin": margin,
            "cell_um": cli._dbox(layout, bb), "setup_gds": setup_gds, "export": export}

class palace_module(thesdk):
    '''EM simulation of a layout with Palace: .simcfg from GDS + ports + stackup,
    solver run on a parameterized frequency range, result viewer.'''

    def __init__(self, *arg):
        self.print_log(type='I', msg='Initializing %s' % (__name__))
        self.proplist = []              # Properties that can be propagated from parent
        self.IOS = Bundle()
        self.IOS.Members['Z'] = IO()    # Results of the simulation
        self.model = 'py'               # Can be set externally, but is not propagated
        self.par = False                # By default, no parallel processing
        self.queue = []                 # By default, no parallel processing

        # -- EM setup (make_simcfg) --
        self.gdsfile = ''        # The layout to simulate (GDS)
        self.pins = []           # Net labels of the ports, in port order
        self.pin_dirs = []       # Direction of each pin: X, -X, Y, -Y, Z, -Z
        self.stackup = ''        # The FEM stackup XML of the PDK (as shipped with setupEM)
        self.margin = 50.0       # EM region margin around the layout, um
        self.z0 = 50.0           # Port reference impedance, ohm
        self.reach = 20.0        # Kept for compatibility; in-plane ports are fed by a drawn
                                 # feed stub, the layout is no longer searched for gaps
        self.feed_gap = 2.0      # In-plane ports: slit width between the metal and the drawn feed stub, um
        self.cell = ''           # Top cell to prepare (default: the only top cell)
        self.outdir = ''         # Where the generated files go (_em_setup.gds, _em.gds,
                                 # _em.simcfg, _em_portmap.json; default: next to the gdsfile)
        self.setup_gds = ''      # Where to write the layout with region and ports
        self.export_gds = ''     # The flat EM layout to export (default <gds>_em.gds)
        self.no_export = False   # Region and ports only, no .simcfg
        self.plugin = ''         # klayout_em_export folder (default: $VIRTUOSO_DIR/.klayout/salt/klayout_em_export)

        # -- Palace run (run_palace): the parameterized frequency range --
        self.fmin = 1e9          # Sweep start frequency, Hz
        self.fmax = 10e9         # Sweep stop frequency, Hz
        self.nfreq = 101         # Number of sweep points
        self.fsweeptype = 'linear'      # 'linear' or 'log'
        self.override_frequency = True  # Write fmin/fmax/nfreq into the Palace config
        self.circuit = ''        # Wrapper netlist after the run: ngspice, vacask, spectre
        self.timeout = 3600.0    # Seconds before the mesh step gives up

        # -- Results --
        self.simcfg = ''         # The .simcfg make_simcfg writes, run_palace reads
        self.model_name = ''     # Model basename (from the .simcfg)
        self.data_dir = ''       # palace_model/<model>_data of the run
        self.results_dir = ''    # output/<model> of the run
        self.results = []        # Touchstone .sNp files of the run
        self.netlists = []       # Wrapper netlists make_netlist wrote
        self.netlist_dir = ''    # Destination folder of the netlist copy (default: the
                                 # nearest spice folder above the .simcfg)
        self.netlist_name = ''   # Basename of the delivered netlist copy, without
                                 # the extension (default: the cellname of the
                                 # .simcfg, or the simcfg stem)
        self.em_result = {}      # Raw result dict of make_simcfg

        if len(arg) >= 1:
            parent = arg[0]
            self.copy_propval(parent, self.proplist)
            self.parent = parent

        self.init()

    def init(self):
        pass  # Currently nothing to add

    # ------------------------------------------------------------------ make_simcfg --

    def _print_em_summary(self, result):
        """Log what make_simcfg did: one entry per port, the region, and the export."""
        lines = []
        for pin, net in result["nets"].items():
            label, bbox = net["label_point_um"], net["metal_bbox_um"]
            lines.append(f"{pin} {net['name']!r}: label at ({label[0]:g}, {label[1]:g}) um "
                         f"-> {net['metal']}")
            lines.append(f"  port {net['port']} (layer {net['port_layer']}/0): {net['settings']}")
            if net.get("note"):
                lines.append(f"  note: {net['note']}")
            for problem in net["problems"]:
                lines.append(f"  PROBLEM: {problem}")
        region = result["region_um"]
        lines.append(f"EM region: ({region[0]:g}, {region[1]:g}) .. ({region[2]:g}, {region[3]:g}) um "
                     f"(margin {result['margin']:g} um around the cell)")
        lines.append(f"layout with region and ports: {result['setup_gds']}")
        export = result.get("export")
        if export:
            lines.append(f"EM export: {export['gds']}")
            lines.append(f"  {export['simcfg']}")
            lines.append(f"  {export['portmap']}")
            for problem in export["checks"]["problems"]:
                lines.append(f"  check: {problem}")
            if export["checks"]["left_out"]:
                lines.append(f"  PROBLEM: ports {export['checks']['left_out']} have incomplete "
                             "settings and are not in the .simcfg")
        self.print_log(type='I', msg="\n".join(lines))

    def make_simcfg(self):
        '''Create the EM setup with the klayout_em_export salt package (imported
        in-process from $VIRTUOSO_DIR/.klayout/salt/klayout_em_export): an EM region
        around the layout with a margin to all directions, and an EM port on each pin
        (`pins`, `pin_dirs`) - every in-plane pin gets a feed stub of its metal drawn
        from the pin's direction (`feed_gap` um off the metal edge facing that side),
        with the port in the slit between, written to the setup and export GDS only -
        then the package's EM export, which writes <gds>_em.gds with <gds>_em.simcfg and
        <gds>_em_portmap.json. Where they go: the output directory `outdir` (created
        when missing), or next to the layout when it is not set; `setup_gds`/`export_gds`
        override the two .gds paths one by one.
        Sets `simcfg` for `run_palace` - the simulation data lands in
        <outdir>/palace_model/<model>_data next to the .simcfg. The PDK for the device
        cells comes from $PDK_ROOT/$PDK (an error when that is not a directory).

        Returns
        -------
        dict
            The builder's result: the ports found, the region, and the export paths.
        '''
        if not (self.gdsfile and os.path.isfile(os.path.expanduser(self.gdsfile))):
            raise FileNotFoundError(f"no such layout: {self.gdsfile!r} - set self.gdsfile")
        if not self.pins:
            raise ValueError("no pins - set self.pins to the net labels of the ports, "
                             "in port order")
        pin_dirs = [str(d).upper() for d in (self.pin_dirs or ["X"] * len(self.pins))]
        bad = [d for d in pin_dirs if d not in DIRECTIONS]
        if bad:
            raise ValueError(f"pin direction {bad[0]!r} is not one of {', '.join(DIRECTIONS)}")
        if len(pin_dirs) != len(self.pins):
            raise ValueError(f"{len(self.pins)} pins, but {len(pin_dirs)} pin directions - "
                             "give one direction per pin, in the same order")
        setup_gds, export_gds = _export_paths(self, self.outdir)
        request = {"gds": os.path.expanduser(self.gdsfile), "pins": list(self.pins),
                   "pin_dirs": pin_dirs, "margin": float(self.margin), "z0": float(self.z0),
                   "reach": float(self.reach), "feed_gap": float(self.feed_gap),
                   "setup_gds": setup_gds,
                   "export": not self.no_export,
                   "export_gds": export_gds,
                   "plugin": self.plugin, "pdk": _pdk_path()}
        for key, val in (("stackup", self.stackup), ("cell", self.cell)):
            if val:
                request[key] = val

        result = build_em_setup(request)
        self.em_result = result
        if result.get("export"):
            self.simcfg = result["export"]["simcfg"]
        self._print_em_summary(result)
        return result

    # ---------------------------------------------------------------- run_palace --

    def _print_log_tail(self, log, lines=10):
        """Log the last non-empty lines of a step's log area."""
        tail = [line for line in log.splitlines() if line.strip()][-lines:]
        self.print_log(type='I', msg="\n".join("  | " + line for line in tail))

    def _wait_for(self, process, app, timeout):
        """Run the Qt event loop until the QProcess has finished (its finished handler
        included). False on timeout."""
        from PySide6.QtCore import QProcess
        end = time.time() + timeout
        while time.time() < end:
            app.processEvents()
            if process.state() == QProcess.NotRunning:
                for _ in range(20):
                    app.processEvents()
                return True
            time.sleep(0.05)
        return False

    def _close_modal_boxes(self, app):
        """Accept whatever modal dialog comes up, so an unattended run never waits for
        a click. Returns the timer to stop when done."""
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QDialog

        def accept_modal():
            widget = app.activeModalWidget()
            if isinstance(widget, QDialog):
                widget.accept()

        closer = QTimer()
        closer.timeout.connect(accept_modal)
        closer.start(500)
        return closer

    def _answer_dialogs(self):
        """Patch Qt's dialogs to return their default answer at once, as setupEM's
        unattended runs (setupem_stage.py's DialogGuard) do."""
        from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox

        def static(answer):
            def f(parent, title, text, *args, **kwargs):
                default = args[1] if len(args) > 1 else kwargs.get("defaultButton")
                return default if default not in (None, QMessageBox.NoButton) else answer
            return staticmethod(f)

        def box_exec(box, *args):
            default = box.defaultButton()
            return int(box.standardButton(default)) if default is not None else int(QMessageBox.Ok)

        def file_dialog(*args, **kwargs):
            return "", ""

        def input_dialog(*args, **kwargs):
            return "", False

        patches = [(QMessageBox, "information", static(QMessageBox.Ok)),
                   (QMessageBox, "question", static(QMessageBox.Yes)),
                   (QMessageBox, "warning", static(QMessageBox.Ok)),
                   (QMessageBox, "critical", static(QMessageBox.Ok)),
                   (QMessageBox, "exec", box_exec), (QMessageBox, "exec_", box_exec)]
        patches += [(QFileDialog, name, staticmethod(file_dialog))
                    for name in ("getOpenFileName", "getSaveFileName", "getExistingDirectory")]
        patches += [(QInputDialog, name, staticmethod(input_dialog))
                    for name in ("getText", "getInt", "getDouble", "getItem")]
        for cls, name, value in patches:
            setattr(cls, name, value)

    @staticmethod
    def _close_setupem(window):
        """Close the setupEM window without a save prompt (as the round trip test does)."""
        window._script_dirty = False
        window._config_baseline = None
        window.close()

    def _apply_frequency_sweep(self, config_path):
        '''Write the parameterized frequency range (`fmin`, `fmax`, `nfreq`, `fsweeptype`)
        into the Palace config.json the model step wrote. The Driven solver reads its
        frequencies from Solver -> Driven -> Samples, with the frequencies in GHz (the
        `fmin`/`fmax` properties are Hz): the Samples list is replaced with one sample
        describing the requested sweep, so the sample list the model step wrote from
        the .simcfg defaults does not survive. A 'frequency' sweep dict found elsewhere
        in the config is updated as well, when a model wrote one. Nothing else is added
        to the config: an unknown key there (e.g. a sweep written under a top-level
        Driven -> Sweeps) makes the Palace run fail before it produces any output.
        '''
        if not os.path.isfile(config_path):
            raise FileNotFoundError(f"no Palace config: {config_path}")
        with open(config_path, encoding="utf-8") as f:
            config = json.load(f)

        fmin_ghz = float(self.fmin) / 1e9
        fmax_ghz = float(self.fmax) / 1e9
        nfreq = int(self.nfreq)
        if fmax_ghz < fmin_ghz:
            raise ValueError(f"sweep stop {self.fmax:g} Hz is below start {self.fmin:g} Hz")
        if self.fsweeptype == 'log' and fmin_ghz <= 0.0:
            raise ValueError(f"a log sweep cannot start at {self.fmin:g} Hz - set fmin above zero")
        single = nfreq < 2 or fmax_ghz == fmin_ghz
        if single:
            sample = {"Type": "Point", "Freq": [fmin_ghz], "SaveStep": 0}
        elif self.fsweeptype == 'log':
            sample = {"Type": "Log", "MinFreq": fmin_ghz, "MaxFreq": fmax_ghz,
                      "FreqStep": (fmax_ghz / fmin_ghz) ** (1.0 / (nfreq - 1)), "SaveStep": 0}
        else:
            sample = {"Type": "Linear", "MinFreq": fmin_ghz, "MaxFreq": fmax_ghz,
                      "FreqStep": (fmax_ghz - fmin_ghz) / (nfreq - 1), "SaveStep": 0}

        found = []

        def walk(node):
            if isinstance(node, dict):
                for key, val in node.items():
                    if key.casefold() == "frequency" and isinstance(val, dict):
                        found.append(val)
                    else:
                        walk(val)

        walk(config)
        for item in found:
            item.update({"type": self.fsweeptype, "min": float(self.fmin),
                         "max": float(self.fmax), "points": nfreq})
        config.setdefault("Solver", {}).setdefault("Driven", {})["Samples"] = [dict(sample)]

        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        self.print_log(type='I', msg=f"frequency sweep: {self.fsweeptype} {self.fmin:g} .. "
                                     f"{self.fmax:g} Hz, {nfreq} points "
                                     f"(Solver.Driven.Samples in {os.path.basename(config_path)}"
                                     + (f"; {len(found)} 'frequency' sweep(s) updated" if found else "") + ")")

    def _model_paths(self):
        """(model, data_dir) of the .simcfg: the model basename and the
        palace_model/<model>_data folder next to it (the saved_values of the export,
        resolved the way run_palace does)."""
        with open(os.path.expanduser(self.simcfg), encoding="utf-8") as f:
            config = json.load(f)
        saved_values = config.get("saved_values", {})
        folder = os.path.dirname(os.path.abspath(os.path.expanduser(self.simcfg)))
        model = saved_values.get("model_basename") \
            or os.path.splitext(os.path.basename(self.simcfg))[0]
        sim_path = saved_values.get("sim_path") or folder
        if not os.path.isabs(sim_path):
            sim_path = os.path.normpath(os.path.join(folder, sim_path))
        return model, os.path.join(sim_path, "palace_model", model + "_data")

    def run_palace(self, mesh_only=False, timeout=None):
        '''Simulate the .simcfg with Palace: opens the model in setupEM (headless), runs
        the Create Model step (reads the GDS, writes the mesh and the Palace config into
        palace_model/<model>_data next to the .simcfg), writes the parameterized
        frequency range (`fmin`, `fmax`, `nfreq`) into the config, and runs the solver
        (`bash run_sim`: run_palace config.json, then combine_snp - the setupEM
        "Run Palace" chain). Sets `results_dir` and `results` (the Touchstone files).

        Parameters
        ----------
        mesh_only : bool
            Stop after the model files (mesh, config) are written; do not run Palace.
        timeout : float
            Seconds before the mesh step gives up (default: the `timeout` property).

        Returns
        -------
        dict
            Paths of the run: the simcfg, the model folder, and the results.
        '''
        if not (self.simcfg and os.path.isfile(os.path.expanduser(self.simcfg))):
            raise FileNotFoundError(f"no .simcfg: {self.simcfg!r} - run make_simcfg first "
                                    "(or set self.simcfg)")
        timeout = timeout or self.timeout
        model, data_dir = self._model_paths()
        self.model_name = model
        self.data_dir = data_dir
        with open(os.path.expanduser(self.simcfg), encoding="utf-8") as f:
            config = json.load(f)
        saved_values = config.get("saved_values", {})

        self.print_log(type='I', msg=f"model '{model}' from {self.simcfg}\n"
                                     f"  GDS:   {saved_values.get('GdsFile', '?')}\n"
                                     f"  ports: {', '.join(str(p.get('portnumber')) for p in config.get('ports', []))}")

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")     # headless: no display needed
        from PySide6.QtCore import QProcess
        from PySide6.QtWidgets import QApplication
        from setupEM import setupEM

        app = QApplication.instance() or QApplication(sys.argv[:1])
        closer = self._close_modal_boxes(app)
        self._answer_dialogs()

        win = setupEM.MainWindow()
        try:
            # ---- 1. open the GDS in setupEM (with its stackup and ports) ----
            win.load_configuration_from_file(os.path.abspath(os.path.expanduser(self.simcfg)))
            win.setPalaceMode()

            # ---- 2. Create Model: run setupEM's model script with no_gui=True ----
            tab = win.create_model_tab
            original_launch_args = tab.model_launch_args
            runner = os.path.join(os.path.dirname(setupEM.__file__), "run_with_overrides.py")

            def launch_args(path):
                got = original_launch_args(path)
                if os.path.basename(str(got[0])) != "run_with_overrides.py":
                    got = [runner] + got
                return got + ["--set", "no_gui=True"]

            tab.model_launch_args = launch_args
            self.print_log(type='I', msg="Create Model (reads the GDS, writes mesh and config) ...")
            started = time.time()
            tab.create_mesh()
            if not self._wait_for(tab.process, app, timeout):
                tab.process.kill()
                raise TimeoutError(f"Create Model did not finish within {timeout:g} s")
            log = tab.log_area.toPlainText()
            if tab.process.exitCode() != 0 or tab.process.error() == QProcess.FailedToStart:
                self._print_log_tail(log, 20)
                raise RuntimeError(f"Create Model failed (exit code {tab.process.exitCode()})")
            self.print_log(type='I', msg=f"  done in {time.time() - started:.0f} s")
            self._print_log_tail(log)
            missing = [name for name in ("config.json", model + ".msh", "port_information.json",
                                         "run_sim")
                       if not os.path.isfile(os.path.join(data_dir, name))]
            if missing:
                self._print_log_tail(log, 20)
                raise RuntimeError(f"Create Model did not write {', '.join(missing)} in {data_dir}")
        finally:
            self._close_setupem(win)
        closer.stop()

        if mesh_only:
            self.print_log(type='I', msg=f"mesh only: model files are in {data_dir}")
            return {"simcfg": self.simcfg, "data_dir": data_dir, "results_dir": "", "results": []}

        # ---- 3. the parameterized frequency range, then Run Palace in the model folder ----
        if self.override_frequency:
            self._apply_frequency_sweep(os.path.join(data_dir, "config.json"))
        if shutil.which("run_palace") is None:
            raise RuntimeError("run_palace is not on the PATH (the Palace wrapper of the "
                               "gds2palace install scripts)")
        self.print_log(type='I', msg="Run Palace ...")
        started = time.time()
        proc = subprocess.run(["bash", "run_sim"], cwd=data_dir)
        if proc.returncode != 0:
            raise RuntimeError(f"Palace run failed (exit code {proc.returncode}), see the log above")
        self.print_log(type='I', msg=f"  done in {time.time() - started:.0f} s")

        out_dir = os.path.join(data_dir, "output", model)
        if not os.path.isfile(os.path.join(out_dir, "port-S.csv")):
            raise RuntimeError(f"no port-S.csv in {out_dir} - the solver run produced no results")
        self.results_dir = out_dir
        self.results = [os.path.join(out_dir, name) for name in sorted(os.listdir(out_dir))
                        if re.search(r"\.s\d+p$", name)]
        self.print_log(type='I', msg="S-parameters:\n  " + "\n  ".join(self.results))
        self.IOS.Members['Z'].Data = {"simcfg": self.simcfg, "model": model, "data_dir": data_dir,
                                      "results_dir": out_dir, "results": self.results}
        return self.IOS.Members['Z'].Data

    # -------------------------------------------------------------- make_netlist --

    def make_netlist(self, simulator=None):
        '''The circuit wrapper netlist from the EM results (the klayout_em_export
        package's tools/spice_wrapper.py): the EM model with the PDK device models at
        the ports that replaced them, from the export's port map (<simcfg>_portmap.json)
        and the best Touchstone result - the EM model with a 0 Hz point (_dc...) is
        what it wants. The netlist is written next to the .sNp, and the main netlist is
        copied into the destination folder (`netlist_dir`; default: the nearest spice
        folder above the .simcfg) as <netlist_name>.ngcir for ngspice,
        <netlist_name>.inc for the other simulators - `netlist_name` names the
        delivered copy (the parent entity of the simulator interface sets it),
        and defaults to the cellname of the .simcfg.
        The contents of the <...>_le file (the equivalent-circuit subckt the wrapper
        instantiates) are appended to the copy after a comment, and include lines are
        commented out, so it stands alone; the copy's top-level subckt is renamed to
        the cellname (the wrapper names it after the result file and the simulator).
        Also works in a separate run, with only `simcfg` set: the results are looked up
        under the .simcfg's palace_model folder. The PDK for the wrapper's model
        libraries comes from $PDK_ROOT/$PDK (an error when that is not a directory).

        Parameters
        ----------
        simulator : str
            'ngspice', 'vacask' or 'spectre' (default: the `circuit` property).

        Returns
        -------
        list
            The files the wrapper wrote next to the result.
        '''
        simulator = str(simulator or self.circuit or '').lower()
        if simulator not in SPICE_SIMULATORS:
            raise ValueError(f"simulator {simulator!r} is not one of "
                             f"{', '.join(SPICE_SIMULATORS)} (give it, or set self.circuit)")
        if not (self.simcfg and os.path.isfile(os.path.expanduser(self.simcfg))):
            raise FileNotFoundError(f"no .simcfg: {self.simcfg!r} - run make_simcfg first")
        portmap = os.path.splitext(os.path.abspath(os.path.expanduser(self.simcfg)))[0] \
            + "_portmap.json"
        if not os.path.isfile(portmap):
            raise FileNotFoundError(f"no port map next to the .simcfg: {portmap} "
                                    "(make_simcfg's export writes it)")
        snp = self._best_result()
        if snp is None:
            raise FileNotFoundError(
                f"no Touchstone result under {self.data_dir or self.simcfg} - run_palace first")
        wrapper = os.path.join(_plugin_root(self.plugin), "tools", "spice_wrapper.py")
        if not os.path.isfile(wrapper):
            raise FileNotFoundError(f"the package's spice_wrapper.py is not at {wrapper}")
        self.print_log(type='I', msg=f"circuit netlist ({simulator}) from {os.path.basename(snp)} ...")
        started = time.time()
        cmd = [sys.executable, wrapper, portmap, snp, "--simulator", simulator,
               "--pdk", _pdk_path()]
        proc = subprocess.run(cmd)
        if proc.returncode != 0:
            raise RuntimeError(f"the circuit wrapper failed (exit code {proc.returncode})")
        folder = os.path.dirname(snp)
        self.netlists = [os.path.join(folder, name) for name in sorted(os.listdir(folder))
                         if os.path.isfile(os.path.join(folder, name))
                         and os.path.getmtime(os.path.join(folder, name)) >= started]
        message = f"  netlist(s) next to the result: {folder}"
        if self.netlists:
            message += "\n  " + "\n  ".join(self.netlists)
        self.print_log(type='I', msg=message)
        self._copy_netlist_to_spice(simulator)
        return self.netlists

    def _copy_netlist_to_spice(self, simulator):
        """Copy the wrapper's main netlist into the destination folder, under a stable
        name a testbench can include: <destination>/<netlist_name>.ngcir for ngspice,
        <destination>/<netlist_name>.inc for the other simulators - `netlist_name`
        names the delivered copy (set by the parent entity of the simulator
        interface), and defaults to the cellname of the .simcfg (or the simcfg
        stem). The destination is `netlist_dir` when it is set
        (created when missing), else the nearest spice folder above the .simcfg's
        folder - the .simcfg can sit deep in the entity tree (e.g. simulations/em/<cell>),
        so the parents are searched for a spice folder, and a warning, with no copy,
        is logged when none is found. The contents of the <...>_le file - the
        equivalent-circuit subckt the main netlist instantiates - are appended to the
        copy after a few blank rows and a one-line comment, so the copy stands alone;
        include lines (.include for ngspice, include for the others) are commented
        out - none of them resolves from the spice folder (the subckt is appended in
        full, the testbench brings the PDK libraries); a trailing `.include` of the _le
        file is dropped instead of commented (a re-included definition would override
        the appended subckt). The copy's
        top-level subckt is renamed to the cellname - on its .subckt/.ends lines only,
        so the file stays as it is otherwise: the wrapper names the subckt after the
        result file and the simulator (<model>_em_dc_deembedded_<simulator>), while a
        testbench instantiates the cell - and one space is put between the cellname
        and its pin list (the wrapper attaches the pins: <name>(<pins>))."""
        if not (self.simcfg and os.path.isfile(os.path.expanduser(self.simcfg))):
            return None
        simcfg_dir = os.path.dirname(os.path.abspath(os.path.expanduser(self.simcfg)))
        if self.netlist_dir:
            spice_dir = os.path.abspath(os.path.expanduser(self.netlist_dir))
            os.makedirs(spice_dir, exist_ok=True)      # an explicit destination is created
        else:
            # the nearest spice folder above the .simcfg's folder
            spice_dir = ''
            folder = simcfg_dir
            for _level in range(5):
                folder = os.path.normpath(os.path.join(folder, '..'))
                if os.path.isdir(os.path.join(folder, 'spice')):
                    spice_dir = os.path.join(folder, 'spice')
                    break
            if not spice_dir:
                self.print_log(type='W', msg=f"no spice folder above {simcfg_dir} - the "
                                             f"{simulator} netlist is not copied (set "
                                             "self.netlist_dir to give the destination)")
                return None
        with open(os.path.expanduser(self.simcfg), encoding="utf-8") as f:
            saved_values = json.load(f).get("saved_values", {})
        simcfg_cell = saved_values.get("cellname") or self.cell \
            or os.path.splitext(os.path.basename(self.simcfg))[0]
        # The delivered copy is named after `netlist_name` when it is set
        # (the parent entity of the simulator interface), else after the
        # cell of the .simcfg - and the copy's top-level subckt is renamed
        # to the same name, so the file the testbench includes instantiates
        # the cell it names.
        cellname = self.netlist_name or simcfg_cell
        suffix = ".ngcir" if simulator == "ngspice" else ".inc"
        comment = "*" if simulator == "ngspice" else "//"
        candidates = [path for path in self.netlists
                      if re.search(rf"_{simulator}\.(cir|inc|scs|spi|sp)$", os.path.basename(path))]
        if not candidates:
            self.print_log(type='W', msg=f"no {simulator} netlist to copy - expected "
                                         f"<result>_{simulator}.cir/.inc next to the result")
            return None
        netlist = sorted(candidates)[0]     # the main netlist (the <...>_le variant is picked below)
        le_candidates = [path for path in self.netlists
                         if re.search(rf"_{simulator}_le\.(cir|inc|scs|spi|sp)$", os.path.basename(path))]
        le_netlist = sorted(le_candidates)[0] if le_candidates else None
        le_name = os.path.basename(le_netlist) if le_netlist else None
        target = os.path.join(spice_dir, cellname + suffix)
        renamed = False         # the copy's top-level subckt renamed to the cellname?
        try:
            if os.path.islink(target) or os.path.exists(target):
                self.print_log(type='W', msg=f"replacing the existing {target} with the netlist copy")
                os.remove(target)
            with open(netlist, encoding="utf-8") as f:
                text = f.read()
            # the wrapper names the top-level subckt after the result file and the
            # simulator (<model>_em_dc_deembedded_<simulator>): a testbench instantiates
            # the cell, so rename it to the cellname in the copy. The <...>_le subckt
            # keeps its name - '_' is a word character, so the token replace does not
            # touch <...>_<simulator>_le (nor its instantiation).
            top = re.search(rf"^\s*\.?\s*subckt\s+(\S+_{simulator})\b", text,
                            re.IGNORECASE | re.MULTILINE)
            if top and top.group(1) != cellname:
                # rename the subckt on its definition and .ends lines only, so the
                # rest of the file (header comments, includes, models) stays as it is
                old = top.group(1)
                lines = text.splitlines(keepends=True)
                for index, line in enumerate(lines):
                    if old in line and re.match(r"\s*\.?\s*(?:subckt|ends)\b", line,
                                                re.IGNORECASE):
                        lines[index] = re.sub(rf"\b{re.escape(old)}\b",
                                              lambda _match: cellname, line)
                text = "".join(lines)
                renamed = True
            # the wrapper attaches the pins to the subckt name (<name>(<pins>)):
            # make sure one space separates the cellname from the pin list
            text = re.sub(rf"(^\s*\.?\s*subckt\s+{re.escape(cellname)})[ \t]*\(",
                          r"\1 (", text, flags=re.IGNORECASE | re.MULTILINE)
            # comment out every include line (.include for ngspice, include for the
            # others): none of them resolves from the spice folder - the _le subckt
            # is appended in full below, and the testbench's own setup brings the
            # PDK libraries (the .osdi primitives are load lines, not includes).
            # A trailing `.include <...>_le...` must go too, even when the wrapper
            # wrote it after the last include: it would re-define the subckt that is
            # appended in full below
            lines = text.splitlines(keepends=True)
            last_alnum = max((i for i, line in enumerate(lines) if line.strip()
                              and not line.lstrip().startswith(("#", "*", "//"))),
                             default=-1)
            for index, line in enumerate(lines):
                if not re.match(r"\s*\.?\s*include\b", line, re.IGNORECASE):
                    continue
                if index > last_alnum:              # a trailing include: drop the line
                    lines[index] = ""
                else:
                    lines[index] = f"{comment} {line}"
            text = "".join(lines)
            with open(target, "w", encoding="utf-8") as out:
                out.write(text)
                if le_netlist:
                    # a few blank rows, then a one-line comment on what comes next:
                    # the contents of the _le file (the equivalent-circuit subckt)
                    out.write("\n\n\n")
                    out.write(f"{comment} contents of {le_name}:\n")
                    with open(le_netlist, encoding="utf-8") as le:
                        shutil.copyfileobj(le, out)     # the whole _le file, verbatim
        except OSError as error:
            self.print_log(type='W', msg=f"could not copy the netlist to {target}: {error}")
            return None
        self.print_log(type='I', msg=f"  netlist copied to {target} from "
                                     f"{os.path.basename(netlist)}"
                                     + (" (the <...>_le subckt appended)" if le_netlist
                                        else " (warning: no <...>_le circuit to append)")
                                     + (" (top-level subckt renamed to the cellname)"
                                        if renamed else ""))
        return target

    # ------------------------------------------------------------------------- show --

    def _venv_executable(self, name):
        """A console script of the Python this entity runs in (the palace venv), else
        from the PATH."""
        candidate = os.path.join(os.path.dirname(sys.executable), name)
        return candidate if os.path.isfile(candidate) else shutil.which(name)

    def best_snp(self, out_dir, model=None):
        """The result file setupEM shows first: _dc_deembedded, _dc, _deembedded, then
        the raw result (the same order the KLayout plug-in's Create Circuit uses)."""
        model = model or self.model_name
        if not (out_dir and os.path.isdir(out_dir)):
            return None
        for suffix in ("_dc_deembedded", "_dc", "_deembedded", ""):
            for name in sorted(os.listdir(out_dir)):
                stem, _ = os.path.splitext(name)
                if re.search(r"\.s\d+p$", name) and stem == model + suffix:
                    return os.path.join(out_dir, name)
        return None

    def _best_result(self):
        """The Touchstone result for make_netlist and show: the best file of the last
        run (`results_dir`, `model_name`); in a separate run, with only `simcfg` set,
        the model folder is resolved from the .simcfg - and when it holds no results,
        the newest Touchstone under the .simcfg's palace_model wins (the _dc files
        first)."""
        model, data_dir = self.model_name, self.data_dir
        if self.simcfg and os.path.isfile(os.path.expanduser(self.simcfg)) \
                and not (model and data_dir):
            model, data_dir = self._model_paths()
            self.model_name, self.data_dir = model, data_dir
        if model and data_dir:
            snp = self.best_snp(os.path.join(data_dir, "output", model), model)
            if snp:
                return snp
        palace_root = os.path.dirname(data_dir) if data_dir else ""
        found = []
        if palace_root and os.path.isdir(palace_root):
            for root, _dirs, files in os.walk(palace_root):
                for name in files:
                    if re.search(r"\.s\d+p$", name):
                        stem = os.path.splitext(name)[0]
                        rank = next((i for i, suffix in enumerate(("_dc_deembedded", "_dc",
                                                                   "_deembedded"))
                                     if stem.endswith(suffix)), 3)
                        found.append((-rank, os.path.getmtime(os.path.join(root, name)),
                                      os.path.join(root, name)))
        return max(found)[2] if found else None

    def show(self, snp=None):
        '''Open the results: setupEM's result viewer (resultViewer) on the S-parameters;
        without a result file, or when the viewer does not take it, setupEM with the
        model, where the result viewer is reachable from the GUI. Needs a display.
        Also works in a separate run, with only `simcfg` set: the results are looked up
        under the .simcfg's palace_model folder.

        Parameters
        ----------
        snp : str
            Result file to open (default: the best Touchstone of the last run, resolved
            from the .simcfg when there was no run in this process).
        '''
        snp = snp or self._best_result()
        env = dict(os.environ)
        env.pop("QT_QPA_PLATFORM", None)     # the viewer window needs the real display
        viewer = self._venv_executable("resultViewer")
        if viewer and snp:
            self.print_log(type='I', msg=f"opening setupEM's result viewer: {snp}")
            proc = subprocess.Popen([viewer, snp], env=env)
            try:
                code = proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                return                       # still running: the viewer window is up
            self.print_log(type='I', msg=f"  result viewer exited (code {code}), "
                                         "opening setupEM with the model instead")
        setupem = self._venv_executable("setupEM")
        if setupem and self.simcfg:
            self.print_log(type='I', msg="opening setupEM with the model (view the results there)")
            subprocess.Popen([setupem, "-simcfg", os.path.abspath(os.path.expanduser(self.simcfg))],
                             env=env)
        else:
            self.print_log(type='I', msg="NOTE: neither resultViewer nor setupEM found (palace "
                                         "venv not on the PATH?) - open the result file by hand:")
            if snp:
                self.print_log(type='I', msg=f"  {snp}")

    # --------------------------------------------------------------- run and main --

    def main(self):
        '''Guideline. Isolate python processing to main method.

        Runs the whole flow: `make_simcfg` (unless `simcfg` is already set) and
        `run_palace`, then `make_netlist` when `circuit` is set, and assigns the
        result paths to the output 'Z'.
        '''
        if not self.simcfg:
            self.make_simcfg()
        results = self.run_palace(mesh_only=False)
        if self.circuit:
            results = dict(results, netlists=self.make_netlist())
        if self.par:
            self.queue.put(results)
        self.IOS.Members['Z'].Data = results

    def run(self, *arg):
        '''Guideline: Define model depencies of executions in `run` method.

        With model 'py': make the simcfg (if needed) and run the Palace simulation.
        '''
        if len(arg) > 0:
            self.par = True      # flag for parallel processing
            self.queue = arg[0]  # multiprocessing.queue as the first argument
        if self.model == 'py':
            self.main()
