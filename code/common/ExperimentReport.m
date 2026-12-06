classdef ExperimentReport
    % Figures, tables and publication of chapter results.
    methods (Static)
        function fig = newFigure(varargin)
            % Create a light figure for legible report graphics.
            % Set the theme before creating axes, without changing the user's defaults.
            fig = figure(varargin{:});
            if isprop(fig,'Theme'), set(fig,'Theme','light'); end
            set(fig,'Color','w');
        end

        function tex = table(headings,rows)
            % Cells may be TeX labels, scalars, or vectors such as a pair of pole times.
            lines = strings(size(rows,1),1);
            for i = 1:size(rows,1)
                values = strings(1,size(rows,2));
                for j = 1:size(rows,2)
                    value = rows{i,j};
                    if isnumeric(value)
                        values(j) = strjoin(compose('%.4g',value(:)),', ');
                    else
                        values(j) = string(value);
                    end
                end
                lines(i) = strjoin(values,' & ') + " \\";
            end
            tex = ["\begin{tabular}{" + "l" + repmat('r',1,numel(headings)-1) + "}";
                strjoin(string(headings),' & ') + " \\\hline"; lines; "\end{tabular}"];
        end

        function publish(n,c,result,figures,names,tableTex)
            % Publish report assets from the same run as the saved trajectories.
            root = fileparts(fileparts(mfilename('fullpath')));
            chapter = sprintf('problem%02d',n);
            local = fullfile(root,chapter,'results');
            report = fullfile(root,'..','tex','chapters','results',chapter);
            if ~isfolder(local), mkdir(local); end
            if ~isfolder(report), mkdir(report); end
            result.config = c;
            save(fullfile(local,'experiment.mat'),'result');
            for j = 1:numel(figures)
                exportgraphics(figures(j),fullfile(report,[names{j} '.pdf']),'ContentType','vector');
            end
            writelines(string(tableTex),fullfile(report,'table.tex'));
            writelines(string(c.stamps{n-1}),fullfile(report,'config.sha256'));
        end
    end
end
