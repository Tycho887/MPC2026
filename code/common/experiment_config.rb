# Ruby's standard YAML parser serves MATLAB and the pdfLaTeX build.
require 'yaml'
require 'json'
require 'digest'

source = File.expand_path('../experiments.yaml', __dir__)
settings = YAML.safe_load(File.read(source))
config = settings.slice('fourtank_constants', *(2..6).map { |n| "problem_#{n}" })
dependencies = {2 => [2], 3 => [2,3], 4 => [2,4,5], 5 => [2,4,5], 6 => [2,4,5,6]}
stamps = dependencies.map do |n, deps|
  subset = config.values_at('fourtank_constants', *deps.map { |k| "problem_#{k}" })
  [n, Digest::SHA256.hexdigest(JSON.generate(subset))]
end.to_h

if ARGV == ['--mpc']
  puts JSON.generate(config.merge(settings.slice(*(8..13).map { |n| "problem_#{n}" }),
                                  'model_stamp' => stamps.fetch(6)))
elsif ARGV.empty?
  puts JSON.generate(config.merge('stamps' => stamps.values))
else
  root = File.expand_path('../../', __dir__)
  lines = ['\DeclareRobustCommand{\ExpValue}[1]{\csname exp.#1\endcsname}']
  flatten = lambda do |key, value|
    if value.is_a?(Hash)
      value.each { |k,v| flatten.call([key,k].reject(&:empty?).join('.'), v) }
    elsif value.is_a?(Array) && value.first.is_a?(Hash)
      # Expose tariff hours and prices as parallel columns in the report.
      value.first.each_key { |k| flatten.call("#{key}.#{k}", value.map { |row| row.fetch(k) }) }
    else
      lines << "\\expandafter\\def\\csname exp.#{key}\\endcsname{#{Array(value).join(', ')}}"
    end
  end
  flatten.call('', config.merge(settings.slice(*(8..13).map { |n| "problem_#{n}" })))
  fit = config.fetch('problem_4')
  flatten.call('fit.percent', config['problem_2']['pump_step_percent'] *
    fit['step_scales'].fetch(fit['fit_step_index'] - 1))
  flatten.call('fit.noise', fit['noise_scales'].fetch(fit['fit_noise_index'] - 1))
  stamps.each do |n, digest|
    path = File.join(root, 'tex/chapters/results', format('problem%02d', n), 'config.sha256')
    unless File.file?(path) && File.read(path).strip == digest
      abort "Problem #{n} results are stale. Run code/problem#{format('%02d', n)}/run.m to refresh the report."
    end
  end
  content = lines.join("\n") + "\n"
  target = ARGV.fetch(0)
  File.write(target, content) unless File.file?(target) && File.read(target) == content
end
