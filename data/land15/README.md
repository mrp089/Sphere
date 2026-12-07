# Land et al. (2015), problem 2: deformed apex positions

`fig6_apex.csv`: the deformed z coordinate of the endocardial and epicardial
apex at 10 kPa from the finest solution of each code in Fig. 6 of

S. Land et al., Verification of cardiac mechanics software: benchmark problems
and solutions for testing active and passive material behaviour,
Proc. R. Soc. A 471 (2015) 20150641, doi:10.1098/rspa.2015.0641 (CC BY 4.0).

Read from the figure as published on PubMed Central (PMC4707707, image
rspa20150641-g6.jpg, 785 x 421 px): the vertical axis was calibrated on its
tick marks (-25.0 mm at row 9, -29.0 mm at row 371, 90.5 px/mm), and each
marker located as the centroid of the pixels of its colour; overlapping
markers were separated by colour. The reading is good to about 0.02 mm.
`ndof` is read from the logarithmic horizontal axis and only orders the
solutions of a code. PUC-FEAP submitted no solution to problem 2. LifeV,
whose solution the authors single out as the largest deviation from the
consensus, has `in_range = 0` and is left out of the ranges quoted in the
paper.
