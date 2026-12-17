"""
======
Palace
======
Palace EM-field simulation interface package for TheSyDeKick.

Drives the open-source Palace FEM solver through the setupEM/gds2palace
workflow (klayout_em_export salt package + setupEM + Palace), in the same
manner as the ads and emx interfaces of this entity: the parent entity
(momem) selects this simulator with model='palace', and run_momem() calls
run() of this class. The Touchstone result is delivered into the entity
simulation folder as <result_filenames>.s<N>p, from where the momem
entity's read_simulation_results() picks it up.

The simulation flow (run):

1. check_environment_variables - the PDK ($PDK_ROOT/$PDK, the open_pdks
   convention), the klayout_em_export salt package
   (KLAYOUT_EM_EXPORT_PLUGIN, or $VIRTUOSO_DIR/.klayout/salt/
   klayout_em_export), and the palace venv on the PATH (setupEM,
   gds2palace, run_palace, resultViewer). The solver run needs Linux.
2. set_simulation_options - the momem_simcmd of the parent: the frequency
   sweep (swpstart/swpstop/swpstep, as in the ads and emx interfaces), the
   port reference impedance (impedance), the EM port pins and their
   directions (pins, pin_dirs - the ports are placed from these net labels
   of the layout), the stackup XML, and the layout (gdsfile, when it is not
   extracted from Virtuoso).
3. generate_gds - the layout: an externally given GDS, or extracted from
   Virtuoso with strmout like the emx interface does (needs VIRTUOSO_DIR,
   TECHLIB and LAYERMAP_PATH).
4. make_em_setup - the klayout_em_export EM export: an EM region around the
   layout (margin), an EM port on each pin - the in-plane pins get a feed
   stub of their metal drawn from the pin's direction - and the PDK device
   replacement. Writes <gds>_em.gds with <gds>_em.simcfg and the port map
   into the entity simulation folder, and sets simcfg.
5. execute_palace_simulation - the .simcfg in setupEM (headless): the
   Create Model step (mesh + Palace config), the parameterized frequency
   range, and the solver run (run_palace + combine_snp).
6. make_netlist - optional circuit wrapper netlist (ngspice, vacask,
   spectre) when the simcmd requests one (circuit): the EM model with the
   PDK device models at the ports.
7. copy_results - the best Touchstone file to
   <momemsimpath>/<result_filenames>.s<N>p.

The solver-dependent work is done by momem.palace.palace_module, ported
from the em_methods entity. This class is the momem-style adapter: it maps
the momem_simcmd parameters and the entity properties onto the module,
runs the flow, and copies the results where the entity looks for them.

Initially written by Miikka Mäki miikka.maki@aalto.fi, 2026.
"""
import os
import sys
from abc import *
from thesdk import *
from momem.palace.palace_module import palace_module

import numpy as np
import subprocess
import shutil
import re


class palace(thesdk):
    """This class is used as instance in momem_simulator property of
    momem class when self.model='palace'. Contains simulator dependent
    definitions.

    Parameters
    ----------
    parent: object, None (mandatory to define). TheSyDeKick parent entity object for this simulator class.

    **kwargs :
       None


    """
    def __init__(self, parent=None, **kwargs):
        if parent == None:
            self.print_log(type='F', msg="Parent of simulator module not given")
        else:
            self.parent = parent

        # -- inputs --
        self._gdsfile = ''       # Externally given layout (simcmd gdsfile)
        self._stackup = ''       # The FEM stackup XML of the solver
        self._cell = ''          # Top cell (default: the only top cell, or cellname
                                 # when the GDS is extracted from Virtuoso)
        self.pins = []           # Net labels of the EM ports, in port order
        self.pin_dirs = []       # Direction of each pin: X, -X, Y, -Y, Z, -Z
        self.margin = 50.0       # EM region margin around the layout, um
        self.feed_gap = 2.0      # In-plane ports: slit of the drawn feed stub, um
        self.z0 = 50.0           # Port reference impedance, ohm

        # -- frequency sweep --
        self.fmin = 1e9          # Sweep start frequency, Hz
        self.fmax = 10e9         # Sweep stop frequency, Hz
        self.nfreq = 101         # Number of sweep points
        self.fsweeptype = 'linear'   # 'linear' or 'log'
        self.timeout = 3600.0    # Seconds before the solver steps give up
        self.mesh_only = False   # Stop after the model files (mesh, config), no solve

        # -- wrapper netlist --
        self.circuit = ''        # ngspice, vacask or spectre ('': no netlist)
        self.netlist_dir = ''    # Destination folder of the netlist copy

        # -- results --
        self.simcfg = ''         # The .simcfg make_em_setup writes
        self.model_name = ''     # Model basename (from the .simcfg)
        self.data_dir = ''       # palace_model/<model>_data of the run
        self.results_dir = ''    # output/<model> of the run
        self.results = []        # Touchstone .sNp files of the run
        self.netlists = []       # Wrapper netlists make_netlist wrote
        self.em_result = {}      # Raw result dict of make_em_setup

    @property
    def pin_attribute_num(self):
        '''
        Pin attribute number for the GDS and simulation. Has to be the same
        for the gds and the simulation.
        '''
        if not hasattr(self, '_pin_attribute_num'):
            self._pin_attribute_num = 2
        return self._pin_attribute_num

    @property
    def techlib(self):
        '''
        String

        Name of the PDK technology library used for the designs.
        Defaults to environment variable os.environ["TECHLIB"].
        '''
        if not hasattr(self, '_techlib'):
            self._techlib = f'{os.environ["TECHLIB"]}'
        return self._techlib
    @techlib.setter
    def techlib(self, value):
        self._techlib = value

    @property
    def layermappath(self):
        '''
        String

        Path to the PDK layer map. Defaults to environment variable
        os.environ["LAYERMAP_PATH"].
        '''
        if not hasattr(self, '_layermappath'):
            self._layermappath = f'{os.environ["LAYERMAP_PATH"]}'
        return self._layermappath
    @layermappath.setter
    def layermappath(self, value):
        self._layermappath = value

    @property
    def pluginpath(self):
        '''String

        Path to the klayout_em_export salt package that builds the EM setup.
        Defaults to environment variable KLAYOUT_EM_EXPORT_PLUGIN, or
        $VIRTUOSO_DIR/.klayout/salt/klayout_em_export.
        '''
        if not hasattr(self, '_pluginpath'):
            self._pluginpath = os.environ.get('KLAYOUT_EM_EXPORT_PLUGIN', '') \
                or os.path.join(os.environ.get('VIRTUOSO_DIR', ''), '.klayout', 'salt',
                                'klayout_em_export')
        return self._pluginpath
    @pluginpath.setter
    def pluginpath(self, value):
        self._pluginpath = value

    @property
    def pdkpath(self):
        '''String

        Path to the PDK folder $PDK_ROOT/$PDK (the open_pdks convention,
        PDK_ROOT=<path-to-pdks>, PDK=<pdk-name>): for the device cells
        of the EM export and the model libraries of the wrapper netlist.
        '''
        if not hasattr(self, '_pdkpath'):
            pdk_root = os.environ.get('PDK_ROOT', '')
            pdk = os.environ.get('PDK', '')
            if not (pdk_root and pdk):
                self.print_log(type='F',
                        msg='No PDK: set the PDK_ROOT and PDK environment variables '
                            '(the open_pdks convention: PDK_ROOT=<path-to-pdks>, '
                            'PDK=<pdk-name>).')
            self._pdkpath = os.path.join(pdk_root, pdk)
        return self._pdkpath
    @pdkpath.setter
    def pdkpath(self, value):
        self._pdkpath = value

    @property
    def stackup(self):
        '''String

        Path to the solver's FEM stackup XML of the PDK (as shipped with
        setupEM). No default is assumed: it is resolved from the stackup
        given in the simcmd, the PALACE_STACKUP environment variable, or an
        explicitly set property - the simulation fails without it.
        '''
        if not hasattr(self, '_stackup'):
            self._stackup = ''
        if not self._stackup:
            self._stackup = os.environ.get('PALACE_STACKUP', '')
        return self._stackup
    @stackup.setter
    def stackup(self, value):
        self._stackup = value

    @property
    def gdsfile(self):
        '''String

        The layout to simulate. An externally given GDS (set via the simcmd
        gdsfile or this property), or the GDS generated into the simulation
        folder with generate_gds() (the strmout extraction from Virtuoso,
        like the emx interface does).
        '''
        if not hasattr(self, '_gdsgenerated'):
            self._gdsgenerated = False
        if self._gdsfile:
            return self._gdsfile
        return f'{self.parent.momemsimpath}/{self.parent.result_filenames}.gds'
    @gdsfile.setter
    def gdsfile(self, value):
        self._gdsfile = value

    @property
    def gdscmd(self):
        '''
        GDS extraction command (used for simulating the design), as in the
        emx interface.

        Can not be set externally, and parsed from other variables:
        libname, cellname, techlib, layermappath, pin_attribute_num
        '''
        if not hasattr(self, '_gdscmd'):
            self._gdscmd = f'cd {os.environ["VIRTUOSO_DIR"]} && strmout -library {self.parent.libname} -strmFile {self.parent.momemsimpath}/{self.parent.result_filenames}.gds \
                    -rundir {os.environ["VIRTUOSO_DIR"]} -topCell {self.parent.cellname} -view layout -techLib {self.techlib} -layermap {self.layermappath} \
                    -logFile {self.parent.momemsimpath}/strmOut.log -summaryFile {self.parent.momemsimpath}/gds_summary.log -verbose -pinAttNum {self.pin_attribute_num}'
        return self._gdscmd

    @property
    def em_module(self):
        '''The Palace simulation module (momem.palace.palace_module) doing the
        solver-dependent work, with this simulator class as its parent.
        '''
        if not hasattr(self, '_em_module'):
            self._em_module = palace_module(self)
        return self._em_module

    def check_environment_variables(self):
        '''
        Checks the environment this simulator runs in.

        PDK_ROOT and PDK point to the PDK folder (the open_pdks convention),
        KLAYOUT_EM_EXPORT_PLUGIN (or VIRTUOSO_DIR with the salt package under
        .klayout/salt) gives the klayout_em_export package that builds the
        EM setup, and the palace venv (setupEM, gds2palace, run_palace) has
        to be on the PATH for the solver run.
        '''
        if not os.path.isdir(self.pdkpath):
            self.print_log(type='F',
                    msg=f'No PDK: $PDK_ROOT/$PDK = {self.pdkpath} is not a directory.')
        if not os.path.isdir(self.pluginpath):
            self.print_log(type='F',
                    msg=f'klayout_em_export not found at {self.pluginpath} '
                        '(set VIRTUOSO_DIR with the salt package under '
                        '.klayout/salt, or KLAYOUT_EM_EXPORT_PLUGIN).')
        for tool in ('setupEM', 'gds2palace', 'run_palace'):
            if shutil.which(tool) is None:
                self.print_log(type='W',
                        msg=f'{tool} is not on the PATH - the simulation run will '
                            'fail unless it is available (the palace venv).')

    def generate_gds(self):
        '''
        Method to generate the GDS file with strmout, like the emx interface
        does. Sets cell to the extracted top cell (parent.cellname).
        '''
        self.print_log(type='I',
                msg=f"Running external command {self.gdscmd}")
        subprocess.check_output(self.gdscmd, shell=True)
        self._gdsgenerated = True
        self._cell = self.parent.cellname

    def set_simulation_options(self, **kwargs):
        ''' Automatically called function to set the simulation settings from
        the momem_simcmd of the parent.

        The frequency plan follows the swpstart/swpstop/swpstep convention of
        the ads and emx interfaces (an explicit swpvalues list degrades to
        min..max with len(swpvalues) points: Palace sweeps min..max with
        nfreq points). impedance is the port reference impedance, pins and
        pin_dirs place the EM ports from the net labels of the layout,
        stackup and gdsfile give the solver inputs when they are not
        extracted, and circuit requests the wrapper netlist after the run.
        '''
        members = list(self.parent.simcmd_bundle.Members.values())
        if not members:
            self.print_log(type='F',
                    msg='No momem_simcmd in the simcmd_bundle of the parent. Fix and run again.')
        if len(members) > 1:
            self.print_log(type='W',
                    msg=f'{len(members)} momem_simcmd objects found, using the first one.')
        val = members[0]

        # -- frequency plan --
        if len(val.swpvalues) > 0:
            self.print_log(type='W',
                    msg='Sweep values not supported for Palace. Simulating '
                        'min..max with len(swpvalues) points.')
            self.fmin = min(float(v) for v in val.swpvalues)
            self.fmax = max(float(v) for v in val.swpvalues)
            self.nfreq = len(val.swpvalues)
        elif any((val.swpstop == None, val.swpstep == None)):
            self.print_log(type='F',
                    msg='Sweep stop and step values not given to momem_simcmd. Fix and run again.')
        else:
            self.fmin = val.swpstart
            self.fmax = val.swpstop
            self.nfreq = int(np.round(val.swpstop / val.swpstep)) + 1
        self.fsweeptype = getattr(val, 'fsweeptype', 'linear')
        if self.fsweeptype == 'log' and float(self.fmin) <= 0.0:
            self.print_log(type='F',
                    msg=f'A log sweep cannot start at {self.fmin:g} Hz. Fix and run again.')

        # -- layout, stackup and ports --
        if getattr(val, 'gdsfile', ''):
            self._gdsfile = val.gdsfile
        if getattr(val, 'stackup', ''):
            self._stackup = val.stackup
        self.pins = list(val.pins)
        self.pin_dirs = [str(d).upper() for d in val.pin_dirs]
        if not self.pins:
            self.print_log(type='F',
                    msg='No pins given to momem_simcmd. Palace places the EM ports from '
                        'these net labels of the layout (pins, pin_dirs). Fix and run again.')

        # -- geometry and solver --
        self.margin = float(val.margin) if val.margin is not None else 50.0
        self.feed_gap = float(val.feed_gap)
        self.z0 = float(val.impedance)
        self.timeout = float(val.timeout)
        self.mesh_only = bool(getattr(val, 'preview', False))
        self.circuit = getattr(val, 'circuit', '')
        self.netlist_dir = getattr(val, 'netlist_dir', '')

        # -- openEMS-only controls, not used by Palace --
        tuned = [name for name, value, default in
                 (('boundaries', val.boundaries, ['PEC'] * 6),
                  ('cells_per_wavelength', val.cells_per_wavelength, 20),
                  ('energy_limit', val.energy_limit, -50),
                  ('refined_cellsize', val.refined_cellsize, 1.0),
                  ('merge_polygon_size', val.merge_polygon_size, 1.0),
                  ('f_target', val.f_target, 10e9),
                  ('preprocess', val.preprocess, False))
                 if value != default]
        if tuned:
            self.print_log(type='W',
                    msg=f"Palace does not use the openEMS mesh controls "
                        f"{', '.join(tuned)} - the mesh is built by setupEM.")

    def make_em_setup(self):
        ''' Creates the EM setup with the klayout_em_export EM export through
        momem.palace.palace_module: the EM region, the EM ports on the pins
        (the in-plane pins get a drawn feed stub), and the PDK device
        replacement. All generated files go into the entity simulation
        folder (momemsimpath). Sets simcfg.
        '''
        if not self.stackup:
            self.print_log(type='F',
                    msg='No stackup for Palace: give the FEM stackup XML in the '
                        'simcmd (stackup) or in the PALACE_STACKUP environment variable.')
        mod = self.em_module
        mod.gdsfile = self.gdsfile
        mod.cell = self._cell
        mod.outdir = self.parent.momemsimpath
        mod.pins = list(self.pins)
        mod.pin_dirs = list(self.pin_dirs)
        mod.stackup = self.stackup
        mod.margin = self.margin
        mod.z0 = self.z0
        mod.feed_gap = self.feed_gap
        mod.fmin, mod.fmax = self.fmin, self.fmax
        mod.nfreq, mod.fsweeptype = self.nfreq, self.fsweeptype
        mod.circuit = self.circuit
        mod.netlist_dir = self.netlist_dir
        mod.timeout = self.timeout
        result = mod.make_simcfg()
        self.simcfg = mod.simcfg
        self.em_result = mod.em_result
        return result

    def execute_palace_simulation(self, mesh_only=None, timeout=None):
        '''Automatically called function to execute the Palace simulation:
        the Create Model step of setupEM (headless) and the solver run
        (run_palace + combine_snp) on the frequency range.
        '''
        if not self.simcfg:
            self.print_log(type='F',
                    msg='No .simcfg: run make_em_setup first.')
        mod = self.em_module
        data = mod.run_palace(mesh_only=self.mesh_only if mesh_only is None else mesh_only,
                              timeout=timeout or self.timeout)
        self.model_name = mod.model_name
        self.data_dir = mod.data_dir
        self.results_dir = mod.results_dir
        self.results = list(mod.results)
        return data

    def make_netlist(self, simulator=None):
        ''' The circuit wrapper netlist from the EM results (the EM model
        with the PDK device models at the ports). The main netlist is copied
        into netlist_dir (default: the nearest spice folder above the
        simulation folder) as <cellname>.ngcir for ngspice, <cellname>.inc
        for the other simulators.
        '''
        mod = self.em_module
        netlists = mod.make_netlist(simulator=simulator or self.circuit)
        self.netlists = list(netlists or [])
        return self.netlists

    def show_results(self, snp=None):
        ''' Opens setupEM's result viewer (resultViewer) on the S-parameters,
        or setupEM with the model. Needs a display.
        '''
        self.em_module.show(snp=snp)

    def copy_results_to_simpath(self):
        ''' Copies the best Touchstone result into the entity simulation
        folder as <result_filenames>.s<N>p, from where the momem entity's
        read_simulation_results() reads it.
        '''
        snp = self.em_module.best_snp(self.results_dir, self.model_name)
        if not snp and self.results:
            snp = self.results[0]
        if not (snp and os.path.isfile(snp)):
            self.print_log(type='F',
                    msg=f'No Touchstone result found (results_dir={self.results_dir}).')
        match = re.search(r'\.s(\d+)p$', os.path.basename(snp))
        suffix = f'.s{match.group(1)}p' if match else '.sp'
        target = os.path.join(self.parent.momemsimpath,
                              f'{self.parent.result_filenames}{suffix}')
        shutil.copyfile(snp, target)
        self.print_log(type='I', msg=f'Copied {snp} to {target}')
        self.results = [target]
        return target

    def run(self):
        """Externally called function to execute Palace EM simulation."""
        self.check_environment_variables()
        self.set_simulation_options()
        if not os.path.isfile(os.path.expanduser(self.gdsfile)):
            self.generate_gds()
        self.make_em_setup()
        self.execute_palace_simulation()
        if self.mesh_only:
            self.print_log(type='W',
                    msg='Mesh-only run: no Touchstone result is produced.')
        else:
            if self.circuit:
                self.make_netlist(self.circuit)
            self.copy_results_to_simpath()
