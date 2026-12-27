DS_simdir_presuf = [
    "/Users/justinfinkel/scratch/pdestrian_output/KuramotoSivashinsky/2026-12-09/01",
    "DirectSimulation/toff0o1_dtsn1o30"
]
exptdir = "/Users/justinfinkel/scratch/pdestrian_output/KuramotoSivashinsky/2026-12-09/06"

NFr = "Float32" 

coefnames = [
    "Kx","Kg",   "Tainv","Gr",
]
coefcombos = [
    [8 ,3.5,       1   ,      1   ,     ],
    [8 ,3.5 ,       1   ,     1.5  ,     ], 
]

consmom = [true,true,false] # conserve [mean velocity, mean-square velocity, mean-cube velocity]
dtstep_numden = [1,60]
dtsnap_numden = [1,30]
toffset_numden = [0,1]

horizon_prepeak_phys_numden = [24,1] # ~ same as avgwindow_target
horizon_postpeak_phys_numden = [6,1] # ~ turnover timescale
avgwindow_target_phys_numden = [15,1] # length of time over which we're sampling extreme time-averages
Ngen = 3 # ~ (horizon_prepeak + horizon_postpeak) / (turnover timescale)
avgwindow_score_phys_numden = [30,3] # turnover timescale
inversetemp = 4000.0
root_mingap_phys_numden = [15,1]


pert_wavenums = [6,7] 
pert_scale = 0.02

qoinames = [
            "upt", "upt_jac", # pointwise 
            "urm", "urm_jac", # regional-mean
            "ugm", "ugm_jac", # global-mean
            "Ept", "Ept_jac", # pointwise 
            "Erm", "Erm_jac", # regional-mean
            "Egm", "Egm_jac", # global-mean 
           ]
qoiname_target = "Ept"
qoiname_score = "Ept"
qoitarget_cquantile = 0.5 # For long time averages, specially selecting initial condition is not usually necessary 
Nbran = 128
Nrun = 4
rngseed = 8337
