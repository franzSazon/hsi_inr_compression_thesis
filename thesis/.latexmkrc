# latexmk config: pdflatex + bibtex, build artifacts go to build/
$pdf_mode = 1;
$out_dir  = 'build';
$bibtex_use = 2;
$pdflatex = 'pdflatex -interaction=nonstopmode -file-line-error -synctex=1 %O %S';
