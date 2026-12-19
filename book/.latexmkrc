# Compile with pdfLaTeX
$pdf_mode = 1;
$pdflatex = 'pdflatex -interaction=nonstopmode -file-line-error -synctex=1 %O %S';

# Keep auxiliary files and output inside build/
$out_dir = 'build';
$aux_dir = 'build';

# Default target
@default_files = ('main.tex');
