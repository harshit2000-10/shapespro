# Runs INSIDE HFSS (IronPython): ansysedt -ng -RunScriptAndExit hfss_script.py ; the job is the dict in the file HFSS_CASE.
# act "build": geometry, boundaries, ports, setup, save.   act "export": S-parameters, convergence and profile.
import os, math, traceback
C = eval(open(os.environ["HFSS_CASE"]).read())
W = C["dir"]
L = open(os.path.join(W, C["act"] + ".txt"), "w")
def log(t):
    L.write(str(t) + "\n"); L.flush()
mm = lambda *q: ["%.9gmm" % v for v in q]
def build():
    ax, by, t, air = C["ax"], C["by"], C["t"], C["air"]
    cell = C["model"] == "cell"
    P = oDesktop.NewProject(); P.InsertDesign("HFSS", "cmp", "DrivenModal", "")
    D = P.SetActiveDesign("cmp"); E = D.SetActiveEditor("3D Modeler")
    E.SetModelUnits(["NAME:Units Parameter", "Units:=", "mm", "Rescale:=", False])
    P.GetDefinitionManager().AddMaterial(["NAME:sample", "CoordinateSystemType:=", "Cartesian", ["NAME:AttachedData"], ["NAME:ModifierData"],
        "permittivity:=", repr(C["er"]), "dielectric_loss_tangent:=", repr(C["tand"])])
    def box(name, z0, dz, mat):
        E.CreateBox(["NAME:BoxParameters"] + sum([[k + ":=", v] for k, v in zip(("XPosition", "YPosition", "ZPosition", "XSize", "YSize", "ZSize"), mm(0, 0, z0, ax, by, dz))], []),
            ["NAME:Attributes", "Name:=", name, "Flags:=", "", "Color:=", "(143 175 243)", "Transparency:=", 0.8, "PartCoordinateSystem:=", "Global", "UDMId:=", "", "MaterialValue:=", "\"%s\"" % mat, "SolveInside:=", True])
    z0 = -air if C["ports"] == 2 else 0.0
    if C["step"]:
        E.Import(["NAME:NativeBodyParameters", "HealOption:=", 0, "Options:=", "-1", "FileType:=", "UnRecognized", "MaxStitchTol:=", -1, "ImportFreeSurfaces:=", False, "GroupByAssembly:=", False, "CreateGroup:=", False, "STLFileUnit:=", "Auto", "MergeFacesAngle:=", -1, "PointCoincidenceTol:=", 1E-06, "CreateLightweightPart:=", False, "ImportMaterialNames:=", False, "SeparateDisjointLumps:=", False, "SourceFile:=", C["step"]])
        solids = list(E.GetObjectsInGroup("Solids"))
        for n in solids:
            E.ChangeProperty(["NAME:AllTabs", ["NAME:Geometry3DAttributeTab", ["NAME:PropServers", n], ["NAME:ChangedProps", ["NAME:Material", "Value:=", "\"sample\""], ["NAME:Solve Inside", "Value:=", True]]]])
        log("imported %s bbox %s volume %s mm3" % (solids, list(E.GetModelBoundingBox()), sum(float(E.GetObjectVolume(n)) for n in solids)))
        box("air", z0, t + air - z0, "vacuum")      # the solid lies inside this box: HFSS gives the overlap to the solid
    elif cell:                                      # periodic walls need one face each: one air box around the slab too
        solids = ["slab"]
        box("slab", 0, t, "sample"); box("air", z0, t + air - z0, "vacuum")
    else:
        solids = ["slab"]
        box("slab", 0, t, "sample"); box("air", t, air, "vacuum")
        if C["ports"] == 2: box("air1", -air, air, "vacuum")
    objs = solids + ["air"] + (["air1"] if not C["step"] and not cell and C["ports"] == 2 else [])
    faces = [(n, int(i), [float(v) for v in E.GetFaceCenter(int(i))]) for n in objs for i in E.GetFaceIDs(n) if len(E.GetFaceCenter(int(i))) == 3]
    B = D.GetModule("BoundarySetup")
    zs = [z0, t + air] if C["ports"] == 2 else [t + air]
    port = [[i for n, i, c in faces if abs(c[2] - z) < 1e-6][0] for z in zs]
    if not cell:
        # the outer boundary of an HFSS model is a perfect conductor: guide walls, the y mirror planes and the short need nothing
        pmc = [i for n, i, c in faces if abs(c[0] - ax) < 1e-6]
        B.AssignPerfectH(["NAME:sym_x", "Faces:=", pmc]); log("magnetic wall on %d faces" % len(pmc))
        for k, (fid, z) in enumerate(zip(port, zs)):
            B.AssignWavePort(["NAME:%d" % (k + 1), "Faces:=", [fid], "NumModes:=", 1, "RenormalizeAllTerminals:=", False, "UseLineModeAlignment:=", False, "DoDeembed:=", True, "DeembedDist:=", mm(air)[0],
                ["NAME:Modes", ["NAME:Mode1", "ModeNum:=", 1, "UseIntLine:=", True, ["NAME:IntLine", "Start:=", mm(ax, 0, z), "End:=", mm(ax, by, z)], "AlignmentGroup:=", 0, "CharImp:=", "Zpi"]],
                "ShowReporterFilter:=", False, "ReporterFilter:=", [True], "UseAnalyticAlignment:=", False])
    else:
        ang = ["Phi:=", "0deg", "Theta:=", "%.12gdeg" % C["theta"]]
        def sidef(a, v):
            q = [ax / 2, by / 2, t + air / 2]; q[a] = v; q = mm(*q)
            return [int(E.GetFaceByPosition(["NAME:FaceParameters", "BodyName:=", "air", "XPosition:=", q[0], "YPosition:=", q[1], "ZPosition:=", q[2]]))]
        for a, (nm, L1) in enumerate((("X", ax), ("Y", by))):
            u0 = mm(0, 0, z0); u1 = mm(0, by, z0) if a == 0 else mm(ax, 0, z0)
            s0 = mm(ax, 0, z0) if a == 0 else mm(0, by, z0); s1 = mm(ax, by, z0)
            B.AssignPrimary(["NAME:P" + nm, "Faces:=", sidef(a, 0), ["NAME:CoordSysVector", "Origin:=", u0, "UPos:=", u1], "ReverseV:=", False])
            B.AssignSecondary(["NAME:S" + nm, "Faces:=", sidef(a, L1), ["NAME:CoordSysVector", "Origin:=", s0, "UPos:=", s1], "ReverseV:=", True, "Primary:=", "P" + nm, "UseScanAngles:=", True] + ang)
        for k, (fid, z) in enumerate(zip(port, zs)):
            mode = lambda i, pol: ["NAME:Mode", "ModeNumber:=", i, "IndexM:=", 0, "IndexN:=", 0, "KC2:=", 0, "PropagationState:=", "Propagating", "Attenuation:=", 0, "PolarizationState:=", pol, "AffectsRefinement:=", True]
            B.AssignFloquetPort(["NAME:%d" % (k + 1), "Faces:=", [fid], "NumModes:=", 2, "DoDeembed:=", True, "DeembedDist:=", mm(air)[0], "RenormalizeAllTerminals:=", False,
                ["NAME:Modes"] + [["NAME:Mode%d" % i, "ModeNum:=", i, "UseIntLine:=", False, "CharImp:=", "Zpi"] for i in (1, 2)], "ShowReporterFilter:=", False, "ReporterFilter:=", [False, False], "UseScanAngles:=", True] + ang +
                [["NAME:LatticeAVector", "Start:=", mm(0, 0, z), "End:=", mm(ax, 0, z)], ["NAME:LatticeBVector", "Start:=", mm(0, 0, z), "End:=", mm(0, by, z)],
                ["NAME:ModesCalculator", "Frequency:=", "%gGHz" % C["f"][-1], "FrequencyChanged:=", False, "PhiStart:=", "0deg", "PhiStop:=", "0deg", "PhiStep:=", "0deg", "ThetaStart:=", "0deg", "ThetaStop:=", "0deg", "ThetaStep:=", "0deg"],
                ["NAME:ModesList", mode(1, "TE"), mode(2, "TM")]])
    A = D.GetModule("AnalysisSetup")
    A.InsertSetup("HfssDriven", ["NAME:S", "Frequency:=", "%.9gGHz" % C["f"][-1], "MaxDeltaS:=", C["dS"], "MaximumPasses:=", C["passes"], "MinimumPasses:=", 3, "MinimumConvergedPasses:=", 2,
        "PercentRefinement:=", 30, "IsEnabled:=", True, "BasisOrder:=", 1, "DoLambdaRefine:=", True, "SaveAnyFields:=", False])
    df = C["f"][1] - C["f"][0] if len(C["f"]) > 1 else 1
    A.InsertFrequencySweep("S", ["NAME:Sw", "IsEnabled:=", True, "RangeType:=", "LinearStep", "RangeStart:=", "%.9gGHz" % C["f"][0], "RangeEnd:=", "%.9gGHz" % C["f"][-1], "RangeStep:=", "%.9gGHz" % df, "Type:=", "Discrete", "SaveFields:=", False])
    P.SaveAs(os.path.join(W, "cmp.aedt"), True)
    log("boundaries %s" % list(B.GetBoundaries())); log("excitations %s" % list(B.GetExcitations())); log("validate %s" % D.ValidateDesign())
def export():
    oDesktop.OpenProject(os.path.join(W, "cmp.aedt")); D = oDesktop.SetActiveProject("cmp").SetActiveDesign("cmp")
    n = C["ports"] * (2 if C["model"] == "cell" else 1)
    D.GetModule("Solutions").ExportNetworkData("", ["S:Sw"], 3, os.path.join(W, "cmp.s%dp" % n), ["All"], False, 50, "S", -1, 1, 15, True, True, False)
    D.ExportConvergence("S", "", os.path.join(W, "conv.txt")); D.ExportProfile("S", "", os.path.join(W, "prof.txt"))
try:
    import ScriptEnv
    ScriptEnv.Initialize("Ansoft.ElectronicsDesktop")
    if C["act"] == "build": build()
    else: export()
    log("OK")
except Exception: log(traceback.format_exc())
try:
    for m in oDesktop.GetMessages("", "", 0): log(m)
except Exception: pass
L.close()
