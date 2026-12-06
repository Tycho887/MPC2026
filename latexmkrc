# Refresh the experiment values before pdfLaTeX reads any chapter.
system('ruby', 'code/common/experiment_config.rb', 'experiment-values.tex') == 0
    or die "Could not prepare experiment values for the report.\n";
