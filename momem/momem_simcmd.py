'''
======================
EMX simulation command
======================

Class for EMX simulation commands

Initially written by Veeti Lahtinen

'''
import os
import sys
from abc import * 
from thesdk import *
from thesdk.iofile import iofile
import numpy as np
import pandas as pd
import pdb

class momem_simcmd(thesdk):
    '''
    Class to provide simulation command parameters to momem testbench.
    When instantiated in the parent class, this class automatically
    attaches spice_simcmd objects to simcmd_bundle -bundle in testbench.
    
    Attributes
    ----------
    parent : object 
        The parent object initializing the spice_simcmd instance. Default None.
    sim : 'sweep'
        Simulation type. Currently 'sweep' only supported
    impedance : int
        Set the port reference impedance when printing S-parameters (default 50 ohm).
    swpstart : float, optional
        Sweep start value. Give either this, swpstop and swpstep or the swpvalues
        Default 0
    swpstop : float, optional
        Sweep stop value. Give either this, swpstart and swpstep or the swpvalues
    swpstep : float, optional
        Sweep step value. Give either this, swpstop and swpstart or the swpvalues
    swpvalues : float, optional
        List of sweep values. Give either this OR swpstart,swpstop and swpstep.
    edge_width : int
        Set edge width in microns. Default 1 micron
    thickness : int
        Set metal thickness in microns. Default 1 micron
    via_separation : int
        Set the value in microns where array of vias is merged into one via. Default
        0.5 microns, but if you don't want to merge, specify 0.
    port_map : list
        Currently only supported in EMX! List of port maps. List of lists,
        e.g. [[P001, IN], [P002, OUT]].
        Attaches a voltage source to each of the pins and ground plane, and includes
        the respective ports.
    exclude_ports : list
        Currently only supported in EMX! List of ports you don't want to solve.
    3d_metals : list
        Currently only supported in EMX! List of layers that you want to use the 
        3D models for. Default: All
    surface_metals : list
        Currently only supported in EMX! List of layers that you want to use the 
        surface metal models for. Typically more useful for thicker metal
        layers. Default: None
    recommended_memory : bool
        Applies for EMX only! Allow EMX to do discretization and interaction computation
        steps and determine a recommended amount of memory and set memory limit to
        the recommendation. 
        Default True.
    label_depth : int
        Applies for EMX only! Default 0 means that EMX oonly considers labels in the
        top-level structure. If label_depth is 1, it looks for substructures of the
        top level as well.
    simultaneous_frequencies : int
        Applies for EMX only! Allows EMX to solve up to specified number of frequencies
        in parallel. Default 0, means that EMX can do as many simultaneous frequencies as it
        profitably can, subject to processor and memory availabiliity.
    parallel : int
        Applies for EMX only! Default 0 means that EMX willl use up to maximum number of CPUs
        allowed for single license. Value -1 will request as many CPUs as there are on the
        machine, possibly requiring multiple licences.
    quasistatic : bool
        Applies for EMX only! Typically in IC applications retardation effects are small,
        thus this option can be used to tell EMX that a quasistatic model is sufficient
        for calculating the interactions between elements.
        Makes simulations faster and use less memory.
        Default True, if False, full wave model is used. 
    key : string
        Applies for EMX only! String to open an encrypted process file.
    edge_mesh : bool
        Applies for ADS only! Enable edge mesh? 
        Default: True.
    mesh_cells : int
        Applies for ADS only! Number of mesh cells per fstop wavelenght.
        Default: 30.
    TL_mesh_cells : int
        Applies for ADS only! Transmission line mesh density. Cells per line width
        Default: 0.
    gdsfile : string
        Applies for Palace and openEMS! Path to the layout GDS to simulate.
        Required - no default is assumed: the simulation fails without it.
        The gdsfile attribute of the parent entity is accepted as well.
        Default ''.
    stackup : string
        Applies for Palace and openEMS! Path to the solver stackup file of the
        PDK: the FEM stackup XML for Palace (as shipped with setupEM), the
        openEMS stackup XML for openEMS. Overrides the PALACE_STACKUP /
        OPENEMS_STACKUP environment variables. No default is assumed: the
        simulation fails without it. Default ''.
    fsweeptype : string
        Applies for Palace and openEMS! 'linear' or 'log'. On openEMS a log sweep
        warns and runs linear (the FDTD excitation is Gaussian). Default 'linear'.
    pins : list
        Applies for Palace only! Net labels of the EM ports, in port order. The ports
        are placed from these labels on the layout metal. Default [].
    pin_dirs : list
        Applies for Palace only! Direction of each pin, in the same order as pins:
        X, -X, Y, -Y for an in-plane port (the sign sets the polarity), Z, -Z for a
        via port to the next metal. Default [].
    margin : float
        Applies for Palace and openEMS! EM region / simulation boundary margin around
        the layout, um. Default None: 50 for Palace, 200 for openEMS.
    feed_gap : float
        Applies for Palace only! Width of the slit between the metal and the drawn
        feed stub of an in-plane port, um. Default 2.0.
    openems_ports : list
        Applies for openEMS only! Explicit port definitions on the layer stack. List
        of dicts with portnumber, voltage, port_Z0, source_layernum, from_layername,
        to_layername and direction. port_Z0 defaults to impedance. Default [].
    boundaries : list
        Applies for openEMS only! The six FDTD boundary conditions.
        Default ['PEC']*6.
    cells_per_wavelength : float
        Applies for openEMS only! FDTD mesh density at fstop. Default 20.
    energy_limit : float
        Applies for openEMS only! FDTD end criterion in dB. Default -50.
    refined_cellsize : float
        Applies for openEMS only! Refined mesh cell size, um. Default 1.0.
    merge_polygon_size : float
        Applies for openEMS only! Polygon merge distance when preprocess is on, um.
        Default 1.0.
    preprocess : bool
        Applies for openEMS only! Merge nearby polygons when reading the GDS.
        Default False.
    f_target : float
        Applies for openEMS only! Frequency of the point metrics (the Z/Y
        parameter matrices, and the 1-2 port device equivalent L/C, R, Q),
        Hz. Default 10e9.
    point_metrics : string
        Applies for openEMS only! Point metrics computed after the run:
        'auto' (the Z/Y matrices at f_target, and for one or two ports the
        series device equivalent: L or C with R and Q), 'z' (the matrices
        only), 'none'. Default 'auto'.
    reciprocity : bool
        Applies for openEMS only! Assume a symmetric 2-port and skip the
        second excitation: only the first port is simulated, S12 := S21
        (reciprocity) and S22 := S11 (equivalent ports) - about half the
        run time, with a warning in the log. Only valid when the two ports
        really are mirror images (same metal and reference impedance,
        mirrored geometry, no asymmetric fill or neighbours). Palace stops
        with an error when this is set. Default False.
    preview : bool
        Applies for openEMS only! Structure preview only, no solver run. For Palace
        this maps to a mesh-only run (no solver run). Default False.
    circuit : string
        Applies for Palace and openEMS! Circuit simulator of the netlist
        written after the run: Palace writes the wrapper netlist with the
        PDK device models ('ngspice', 'vacask' or 'spectre'), openEMS the
        SPICE equivalent circuit of the EM result ('ngspice' or 'vacask').
        Default '' (no netlist).
    netlist_dir : string
        Applies for Palace and openEMS! Destination folder of the netlist copy.
        Default '': the spice folder of the parent entity (<entitypath>/spice).
        The delivered netlist is named after the parent entity
        (<parent name>.ngcir for ngspice, <parent name>.inc for the others).
    timeout : float
        Applies for Palace and openEMS! Seconds before the solver steps give up.
        Default 3600.0.

    Examples
    --------
    EMX sweep from 0 to 100 GHz with 1GHz steps and default edge_width, thickness and via_separation:: 

        _=momem_simcmd(self,impedance=50,
                swpstart=0,swpstop=100e9,swpstep=1e9,
                port_map=self.port_map)

    ADS sweep from 0 to 100 GHz with 1GHz steps and default mesh settings:: 
        _=momem_simcmd(self, swpstop=100e9, swpstep=1e9)

    Palace sweep from 1 to 10 GHz with 101 points, ports placed from the net
    labels rf_in and rf_out, and an ngspice wrapper netlist after the run::

        _=momem_simcmd(self, swpstart=1e9, swpstop=10e9, swpstep=0.09e9,
                stackup='pdk_FEM_stackup.xml',   # the FEM stackup XML of the PDK
                pins=['rf_in', 'rf_out'], pin_dirs=['-X', 'X'],
                circuit='ngspice')

    openEMS sweep from 0 to 10 GHz with 401 points, explicit ports on the
    layer stack (layer names and numbers as defined by the openEMS stackup
    of the PDK), and an ngspice equivalent circuit after the run::

        _=momem_simcmd(self, swpstart=0, swpstop=10e9, swpstep=0.025e9,
                stackup='pdk_openems_stackup.xml',
                openems_ports=[{'portnumber': 1, 'voltage': 1, 'port_Z0': 50,
                                'source_layernum': 1, 'from_layername': 'GND',
                                'to_layername': 'Metal1', 'direction': 'z'},
                               {'portnumber': 2, 'voltage': 1, 'port_Z0': 50,
                                'source_layernum': 2, 'from_layername': 'GND',
                                'to_layername': 'Metal1', 'direction': 'z'}],
                circuit='ngspice')
    '''

    @property
    def _classfile(self):
        return os.path.dirname(os.path.realpath(__file__)) + "/"+__name__

    def __init__(self,parent,**kwargs):
        try:
            self.parent = parent
            self.sim = kwargs.get('sim','sweep')
            self.impedance = kwargs.get('impedance',50)
            self.swpstart = kwargs.get('swpstart',0)
            self.swpstop = kwargs.get('swpstop',None)
            self.swpstep = kwargs.get('swpstep',None)
            self.swpvalues = kwargs.get('swpvalues',[]) if type(kwargs.get('swpvalues', [])) == list else [kwargs.get('swpvalues')]
            self.edge_width = kwargs.get('edge_width',1)
            self.thickness = kwargs.get('thickness',1)
            self.via_separation = kwargs.get('via_separation',0.5)
            self.edge_mesh = kwargs.get('edge_mesh',True)
            self.mesh_cells = kwargs.get('mesh_cells',30)
            self.TL_mesh_cells = kwargs.get('TL_mesh_cells',0)
            self.thickness = kwargs.get('thickness',1)
            self.port_map = kwargs.get('port_map',[]) if type(kwargs.get('port_map', [])) == list else [kwargs.get('port_map')]
            self.exclude_ports = kwargs.get('exclude_ports',[]) if type(kwargs.get('exclude_ports', [])) == list else [kwargs.get('exclude_ports')]
            self.multid_metals = kwargs.get('3d_metals',[]) if type(kwargs.get('3d_metals', [])) == list else [kwargs.get('3d_metals')]
            self.surface_metals = kwargs.get('surface_metals',[]) if type(kwargs.get('surface_metals', [])) == list else [kwargs.get('surface_metals')]
            self.recommended_memory = kwargs.get('recommended_memory',True)
            self.label_depth = kwargs.get('label_depth',0)
            self.simultaneous_frequencies = kwargs.get('simultaneous_frequencies',0)
            self.parallel = kwargs.get('parallel',0)
            self.quasistatic = kwargs.get('quasistatic',True)
            self.key = kwargs.get('key',None)
            # -- open-source EM solvers (palace, openems) --
            self.gdsfile = kwargs.get('gdsfile','')
            self.stackup = kwargs.get('stackup','')
            self.fsweeptype = kwargs.get('fsweeptype','linear')
            self.pins = kwargs.get('pins',[]) if type(kwargs.get('pins', [])) == list else [kwargs.get('pins')]
            self.pin_dirs = kwargs.get('pin_dirs',[]) if type(kwargs.get('pin_dirs', [])) == list else [kwargs.get('pin_dirs')]
            self.margin = kwargs.get('margin',None)
            self.feed_gap = kwargs.get('feed_gap',2.0)
            self.openems_ports = kwargs.get('openems_ports',[]) if type(kwargs.get('openems_ports', [])) == list else [kwargs.get('openems_ports')]
            self.boundaries = kwargs.get('boundaries',['PEC']*6)
            self.cells_per_wavelength = kwargs.get('cells_per_wavelength',20)
            self.energy_limit = kwargs.get('energy_limit',-50)
            self.refined_cellsize = kwargs.get('refined_cellsize',1.0)
            self.merge_polygon_size = kwargs.get('merge_polygon_size',1.0)
            self.preprocess = kwargs.get('preprocess',False)
            self.f_target = kwargs.get('f_target',10e9)
            self.point_metrics = kwargs.get('point_metrics','auto')
            self.reciprocity = kwargs.get('reciprocity',False)
            self.preview = kwargs.get('preview',False)
            self.circuit = kwargs.get('circuit','')
            self.netlist_dir = kwargs.get('netlist_dir','')
            self.timeout = kwargs.get('timeout',3600.0)
        except:
            self.print_log(type='E',msg=traceback.format_exc())
            self.print_log(type='F', msg="Simulation command definition failed.")

        if hasattr(self.parent,'simcmd_bundle'):
            self.parent.simcmd_bundle.new(name=self.sim,val=self)

