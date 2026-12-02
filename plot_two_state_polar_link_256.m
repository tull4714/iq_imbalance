%% plot_two_state_polar_link_256.m
%  Loads the 256-QAM results of run_iq_imbal_two_state_polar_v5.py and draws the figures.
%     two_state_polar_link_E432.mat, two_state_polar_link_E280.mat
%     -> per channel: summary (BLER, coded BER, raw BER); both code rates in one figure
%  Code rate: R = 0.463 (E = 432) solid lines / filled markers, R = 0.714 (E = 280) dotted lines / open markers.
%  Green diamonds (markers only) = theoretical uncoded BER of the proposed method.
%  The proposed method is also drawn with markers only, on top of the line without I/Q imbalance.
%  Every line has its own legend entry, e.g. 'Proposed, R = 0.463'.
%  Requires MATLAB R2016b or later (local functions in a script).
clear; close all; clc;

%% ------------------------------ settings ------------------------------
data_dir    = '.';                 % folder that holds the two .mat files
save_fig = true;                   % save every figure
fig_dir  = fullfile(data_dir, 'fig_matlab');
fig_fmt  = {'eps', 'png'};
show_head = false;                 % header text above the panels (off for the paper)

min_blk_err = 1;                   % BLER / coded BER points with fewer block errors are not drawn
cut_after_zero = true;             % BLER / coded BER: 블록 오류가 0인 첫 점 이후는 그리지 않음 (고립된 1-오류 점 제거)

show_pred   = true;                % draw the predictions
lw = 1.2;  ms = 5;  fs = 9;

% scheme / method -> {legend text, colour, line style, marker}
sty = struct();
sty.ideal      = {'No I/Q imbalance',                         [0 0 0],          '-',  'none'};
sty.uncomp     = {'Uncompensated',                            [0.55 0 0.75],    '--', 'none'};   % 보라
sty.prop       = {'Proposed',                                 [0.85 0 0],       '-',  'o'};
sty.huang      = {'Huang et al.',                             [0 0.2 0.9],      '-',  's'};
sty.huang_flat = {'Huang et al. (assumed P, flat)',           [0 0.55 0],       '--', '^'};
sty.theory     = {'Theory (proposed)',                        [0 0.6 0],        'none', 'd'};   % 녹색, 마커만
% code rate (order of link_E) -> line style and marker filling; this replaces the line style of sty
rate_ls   = {'-', ':'};
rate_fill = [true false];
show_rate_text = false;           % R 값을 곡선 옆에 글자로 표시 (범례에 이미 있음)
stagger_raw = true;               % uncoded BER: 제안 기법과 이론치의 마커를 한 점씩 엇갈려 표시
ideal_lw_raw = lw + 1;            % uncoded BER에서 ideal 선 굵기 (마커 뒤에서도 보이게)
prop_marker_only = true;          % 제안 기법은 마커만 (선 없음): ideal 선 위에 마커가 놓여 일치가 보임
leg_loc = 'southwest';            % 범례 위치 (waterfall 곡선의 왼쪽 아래가 비어 있음)

hide = {'huang_flat'};             % 그리지 않을 기법 (비우면 {} )
pred_keys = {'rawber'};            % 예측 점선을 그릴 지표 ('bler', 'ber', 'rawber' 중 선택)
pred_schemes = {'ideal', 'prop'};

if save_fig && ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

%% ========================= experiment 2: link =========================
M = 256;                                                  % modulation of the v5 runs
link_E = [432 280];                                       % 함께 그릴 부호 (E 값) -> R = A/E
LL = {};
for e = link_E
    f = fullfile(data_dir, sprintf('two_state_polar_link_E%d.mat', e));
    if exist(f, 'file'), LL{end + 1} = load(f); else, warning('%s not found - skipped.', f); end %#ok<SAGROW>
end
if ~isempty(LL)
    L = LL{1};
    schemes  = strtrim(cellstr(L.schemes));   schemes  = schemes(:).';
    channels = strtrim(cellstr(L.channels));  channels = channels(:).';
    for j = 1:numel(LL)
        fprintf('[link] polar A=%d, E=%d (R=%.3f), N=%d, list %d | feedback SNR %g dB | state error %g deg / %g dB\n', ...
            LL{j}.polar_A, LL{j}.polar_E, LL{j}.polar_rate, LL{j}.polar_N, LL{j}.polar_list, ...
            LL{j}.fb_snr_link, LL{j}.state_psi_err, LL{j}.state_gain_db);
    end
    info = struct();                                      % 지표 -> {세로축 이름, 로그축 여부, 세로축 범위}
    info.bler   = {'BLER',                            true,  [1e-4 1]};
    info.ber    = {'Coded BER',                       true,  [1e-5 1]};
    info.rawber = {'Uncoded (raw) BER',               true,  [1e-2 1]};
    info.evm    = {'EVM [%]',                         false, []};
    info.thr    = {'Throughput [info bits / symbol]', false, []};
    fig_specs = {{'bler', 'ber', 'rawber'}, 'summary'};      % {한 그림에 묶을 지표들, 파일 이름}
    % EVM / throughput 그림을 다시 그리려면 아래 두 줄을 fig_specs에 추가:
    %   {'evm'}, 'evm';   {'thr'}, 'thr'

    for ic = 1:numel(channels)
        for ig = 1:size(fig_specs, 1)
            keys = fig_specs{ig, 1};  nk = numel(keys);
            fig = figure('Name', [fig_specs{ig, 2} ' ' channels{ic}], 'Color', 'w', ...
                'Position', [80 120 330 * nk + 100 400]);
            for ik = 1:nk
                key = keys{ik};  ki = info.(key);
                ax = subplot(1, nk, ik);  hold(ax, 'on');
                hl = gobjects(0);                                           % 범례 순서 = 그린 순서
                for j = 1:numel(LL)
                    L = LL{j};
                    tag = sprintf('%dQAM_%s', M, channels{ic});
                    if ~isfield(L, ['ebn0_' tag]), continue; end
                    x = double(L.(['ebn0_' tag])(:));
                    for is = 1:numel(schemes)
                        s = schemes{is};  st = sty.(s);
                        if exist('hide', 'var') && any(strcmp(s, hide)), continue; end
                        y = double(L.(sprintf('%s_%s_%s', key, s, tag))(:));
                        if any(strcmp(key, {'bler', 'ber'}))                  % 오류 수가 적은 지점 숨김
                            nb = double(L.(sprintf('nblkerr_%s_%s', s, tag))(:));
                            y(nb < min_blk_err) = NaN;
                            k1 = find(nb > 0, 1);                               % 첫 오류 점
                            if cut_after_zero && ~isempty(k1)
                                k0 = find(nb(k1:end) == 0, 1) + k1 - 1;         % 그 뒤 첫 무오류 점
                                if ~isempty(k0), y(k0:end) = NaN; end
                            end
                        end
                        if ki{2}, y(y <= 0) = NaN; end
                        if rate_fill(j), mfc = st{2}; else, mfc = 'none'; end
                        rtxt = sprintf(', R = %.3f', double(L.polar_rate));
                        ls = rate_ls{j};
                        if prop_marker_only && strcmp(s, 'prop'), ls = 'none'; end
                        h = plot(ax, x, y, 'Color', st{2}, 'LineStyle', ls, 'Marker', st{4}, ...
                            'LineWidth', lw, 'MarkerSize', ms, 'MarkerFaceColor', mfc, 'DisplayName', [st{1} rtxt]);
                        hl(end + 1) = h; %#ok<AGROW>
                        if strcmp(key, 'rawber') && strcmp(s, 'ideal'), set(h, 'LineWidth', ideal_lw_raw); end
                        if stagger_raw && strcmp(key, 'rawber') && strcmp(s, 'prop')
                            set(h, 'MarkerIndices', 1:2:numel(x));                 % 홀수 번째 점에만 마커
                        end
                        pname = sprintf('%s_pred_%s_%s', key, s, tag);          % raw BER: 제안 기법의 이론 곡선
                        if strcmp(key, 'rawber') && strcmp(s, 'prop') && isfield(L, pname)
                            tt = sty.theory;
                            if rate_fill(j), tfc = tt{2}; else, tfc = 'none'; end
                            hp = plot(ax, x, double(L.(pname)(:)), 'Color', tt{2}, 'LineStyle', tt{3}, ...
                                'Marker', tt{4}, 'MarkerFaceColor', tfc, 'LineWidth', lw, ...
                                'MarkerSize', ms + 1, 'DisplayName', [tt{1} rtxt]);
                            hl(end + 1) = hp; %#ok<AGROW>
                            if stagger_raw
                                set(hp, 'MarkerIndices', 2:2:numel(x));            % 짝수 번째 점에만 마커
                            end
                        end
                    end
                    yi = double(L.(sprintf('%s_ideal_%s', key, tag))(:));       % ideal 곡선 옆에 변조 이름
                    v = find(yi > 0);
                    if show_rate_text && ~isempty(v)
                        k = v(ceil(numel(v) / 2));
                        text(ax, x(k), yi(k), sprintf('  R = %.2f', double(L.polar_rate)), 'FontSize', fs, ...
                            'VerticalAlignment', 'bottom', 'HorizontalAlignment', 'left');
                    end
                end
                if ki{2}, set(ax, 'YScale', 'log'); end
                if ~isempty(ki{3}), ylim(ax, ki{3}); end
                grid(ax, 'on');  box(ax, 'on');  set(ax, 'FontSize', fs);
                xlabel(ax, 'E_b/N_0 per information bit [dB]');  ylabel(ax, ki{1});
                legend(ax, hl, 'Location', leg_loc, 'FontSize', fs - 2);  % 모든 칸에 범례
            end
            if show_head
                annotation(fig, 'textbox', [0 0.94 1 0.06], 'String', sprintf(['%d-QAM, %s, polar (A=%d, ', ...
                    'E=%s), feedback SNR %g dB'], M, channels{ic}, L.polar_A, mat2str(link_E), L.fb_snr_link), ...
                    'EdgeColor', 'none', 'HorizontalAlignment', 'center', 'FontSize', fs);
            end
            save_figure(fig, fig_dir, sprintf('two_state_polar_%s_%dQAM_%s', fig_specs{ig, 2}, M, channels{ic}), ...
                fig_fmt, save_fig);
        end
    end
end

function save_figure(fig, fig_dir, name, fmts, enable)
if ~enable, return; end
for i = 1:numel(fmts)
    file = fullfile(fig_dir, [name '.' fmts{i}]);
    if exist('exportgraphics', 'file')                       % R2020a or later
        if any(strcmp(fmts{i}, {'pdf', 'eps'})), exportgraphics(fig, file, 'ContentType', 'vector');
        else, exportgraphics(fig, file, 'Resolution', 300); end
    else
        set(fig, 'PaperPositionMode', 'auto');
        if strcmp(fmts{i}, 'pdf')
            pos = get(fig, 'PaperPosition');  set(fig, 'PaperSize', pos(3:4));
        end
        if strcmp(fmts{i}, 'eps'), print(fig, file, '-depsc', '-painters');
        else, print(fig, file, ['-d' fmts{i}], '-r300'); end
    end
end
end