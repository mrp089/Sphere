# Sphere: 0D ventricle roadmap
#
#   make          build roadmap/roadmap.pdf
#   make table    regenerate roadmap/tables/*.tex from scripts/thick_sphere_0d.py (numpy only)
#   make figures  regenerate roadmap/figures/*.pdf (numpy + matplotlib)
#   (both also run scripts/kolawole_fit.py, scripts/klotz_check.py, scripts/cohort_prediction.py,
#    scripts/cohort_reanalysis.py, scripts/spheroid_0d.py, scripts/cylinder_0d.py, scripts/spheroid_fits.py)
#   make check    run the script's consistency checks without writing tables
#   make clean    remove LaTeX build files
#   make distclean  also remove the PDF
#
#   scripts/kolawole_geometry.py and scripts/kolawole_perimeter.py need the raw phantom data
#   of the authors (not in git) and are run by hand; their outputs in data/kolawole23/ are committed
#   scripts/cylinder_block_check.py needs the svZeroDSolver build of the ChamberCylinder branch (with
#   data/cylinder/svzerod_chamber_cylinder_ho.patch) and is run by hand; its output
#   data/cylinder/chamber_cylinder_block.csv is committed

DOC     := roadmap/roadmap
TABLES  := roadmap/tables
SCRIPT  := scripts/thick_sphere_0d.py
KOLAWOLE := scripts/kolawole_fit.py
KLOTZ    := scripts/klotz_check.py
COHORT   := scripts/cohort_prediction.py
REANALYSIS := scripts/cohort_reanalysis.py
SPHEROID   := scripts/spheroid_0d.py
SPHFITS    := scripts/spheroid_fits.py
CYLINDER   := scripts/cylinder_0d.py
PYTHON  ?= python3
LATEXMK := latexmk -pdf -cd -interaction=nonstopmode -halt-on-error

TABLE_FILES := $(TABLES)/numbers.tex $(TABLES)/thick_vs_thin.tex \
               $(TABLES)/material_dependence.tex $(TABLES)/kappa_sensitivity.tex \
               $(TABLES)/load_share.tex $(TABLES)/kolawole_fit_data.tex $(TABLES)/kolawole_fit_rmse.tex \
               $(TABLES)/kolawole_fit_params.tex $(TABLES)/kolawole_fit_c1_free.tex $(TABLES)/kolawole_fit_c1_known.tex \
               $(TABLES)/kolawole_fit_geometry.tex \
               $(TABLES)/kolawole_fit_numbers.tex $(TABLES)/klotz_fit.tex $(TABLES)/klotz_numbers.tex \
               $(TABLES)/cohort_numbers.tex $(TABLES)/cohort_observed.tex $(TABLES)/cohort_refits.tex \
               $(TABLES)/cohort_summary.tex $(TABLES)/cohort_exponent.tex $(TABLES)/cohort_windows.tex \
               $(TABLES)/cohort_reanalysis_numbers.tex \
               $(TABLES)/spheroid_model.tex $(TABLES)/spheroid_basis.tex $(TABLES)/spheroid_model_numbers.tex \
               $(TABLES)/spheroid_variants.tex $(TABLES)/spheroid_phantoms.tex $(TABLES)/spheroid_clamped.tex \
               $(TABLES)/spheroid_fits_numbers.tex $(TABLES)/spheroid_reserve.tex $(TABLES)/spheroid_reserve_geom.tex \
               $(TABLES)/spheroid_reserve_numbers.tex $(TABLES)/spheroid_rounding.tex \
               $(TABLES)/spheroid_rounding_conv.tex $(TABLES)/cylinder_numbers.tex \
               $(TABLES)/spheroid_cylinder.tex $(TABLES)/spheroid_cylinder_numbers.tex $(TABLES)/spheroid_cylinder_fits.tex
FIGURES      := roadmap/figures
FIGURE_FILES := $(FIGURES)/fig_thick_vs_thin.pdf $(FIGURES)/fig_thin_wall_error.pdf \
                $(FIGURES)/fig_material_dependence.pdf $(FIGURES)/fig_load_share.pdf \
                $(FIGURES)/fig_kappa.pdf $(FIGURES)/fig_gamma_eff.pdf \
                $(FIGURES)/fig_kolawole_fits.pdf $(FIGURES)/fig_kolawole_c1.pdf $(FIGURES)/fig_kolawole_geometry.pdf \
                $(FIGURES)/fig_klotz.pdf \
                $(FIGURES)/fig_cohort_prediction.pdf $(FIGURES)/fig_cohort_observed.pdf \
                $(FIGURES)/fig_cohort_zerofit.pdf $(FIGURES)/fig_cohort_refits.pdf $(FIGURES)/fig_cohort_ridge.pdf \
                $(FIGURES)/fig_cohort_pv_current.pdf $(FIGURES)/fig_cohort_pv_closures.pdf \
                $(FIGURES)/fig_cohort_res_current.pdf $(FIGURES)/fig_cohort_res_closures.pdf \
                $(FIGURES)/fig_spheroid_model.pdf $(FIGURES)/fig_spheroid_phantoms.pdf \
                $(FIGURES)/fig_spheroid_cohort.pdf $(FIGURES)/fig_spheroid_pv_cohort.pdf \
                $(FIGURES)/fig_spheroid_reserve.pdf $(FIGURES)/fig_spheroid_cylinder.pdf $(FIGURES)/fig_cylinder_fits.pdf

.PHONY: all pdf table figures check clean distclean

all: pdf

pdf: $(DOC).pdf

$(DOC).pdf: $(DOC).tex roadmap/refs.bib $(TABLE_FILES) $(FIGURE_FILES)
	$(LATEXMK) $(DOC).tex

# The generated tables and figures are committed, so the PDF builds without Python.
# Run `make table figures` after changing the script.
table: $(SCRIPT) $(KOLAWOLE) $(KLOTZ) $(COHORT) $(REANALYSIS) $(SPHEROID) $(CYLINDER) $(SPHFITS)
	$(PYTHON) $(SCRIPT) --tables $(TABLES)
	$(PYTHON) $(KOLAWOLE) --tables $(TABLES)
	$(PYTHON) $(KLOTZ) --tables $(TABLES)
	$(PYTHON) $(COHORT) --tables $(TABLES)
	$(PYTHON) $(REANALYSIS) --tables $(TABLES)
	$(PYTHON) $(SPHEROID) --tables $(TABLES)
	$(PYTHON) $(CYLINDER) --tables $(TABLES)
	$(PYTHON) $(SPHFITS) --tables $(TABLES)

figures: $(SCRIPT) $(KOLAWOLE) $(KLOTZ) $(COHORT) $(REANALYSIS) $(SPHEROID) $(CYLINDER) $(SPHFITS)
	$(PYTHON) $(SCRIPT) --figures $(FIGURES)
	$(PYTHON) $(KOLAWOLE) --figures $(FIGURES)
	$(PYTHON) $(KLOTZ) --figures $(FIGURES)
	$(PYTHON) $(COHORT) --figures $(FIGURES)
	$(PYTHON) $(REANALYSIS) --figures $(FIGURES)
	$(PYTHON) $(SPHEROID) --figures $(FIGURES)
	$(PYTHON) $(SPHFITS) --figures $(FIGURES)

check: $(SCRIPT) $(SPHEROID) $(CYLINDER)
	$(PYTHON) $(SCRIPT)
	$(PYTHON) $(SPHEROID)
	$(PYTHON) $(CYLINDER)

clean:
	latexmk -c -cd $(DOC).tex
	rm -f $(DOC).bbl $(DOC).run.xml roadmap/*.synctex.gz

distclean:
	latexmk -C -cd $(DOC).tex
	rm -f $(DOC).bbl $(DOC).run.xml roadmap/*.synctex.gz
