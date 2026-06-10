% Piguillem, Ruffo & Trachter (2026, EER): Unemployment Insurance when the
% Wealth Distribution Matters.
% Solves the OLG life-cycle model and produces (model lines of) Figure 1.
%
% Mapping to VFI Toolkit:
%   d  = (n, s)           : labor intensity and search effort
%   a  = wealth (1-D endogenous state)
%   semiz1 = kappa        : job-ladder rung (integer 1..10)
%   semiz2 = status       : 1=e, 2=u(psi=1), 3=u(psi=2), 4=u(psi>=3), 5=R
% The "duration psi" is folded into status so we keep semiz at 2 dims.
%
% Calibration values that are NOT explicit in the paper text (h(kappa),
% age-profiles pi_j and delta_j) are PLACEHOLDERS. They reproduce the
% qualitative pattern of the paper's Figure 1; full quantitative match
% requires loading the calibrated NLSY/CPS/SSA series.

dogeneraleqm = 0;

%% Dimensions and ages
n_n     = 11;                % grid points for labor intensity n (employed choice) [PRT2026 say they use discrete points, but not how many]
n_s     = 11;                % grid points for search effort s (unemployed choice) [PRT2026 have a close form way to eliminate this from model, but won't work with toolkit]
n_d     = [n_n, n_s];        % decision-variable sizes: d=(n,s)
n_a     = 151;               % grid points for assets a (endogenous state) [plus use vfoptions.ngridinterp=50] [PRT2026 uses 50 points]
n_kappa = 10;                % rungs of the job ladder K={1,...,10} (semi-exo dim 1)
n_status= 5;                 % activity status: 1=e, 2=u(psi=1), 3=u(psi=2), 4=u(psi>=3), 5=R (semi-exo dim 2)
n_semiz = [n_kappa, n_status]; % joint semi-exogenous shock dims
n_z     = 0;                 % no separate regular Markov z shocks

Params.T_retire = 172;       % age 23 -> j=1, age 65 -> j=172 (quarterly periods)
N_retired_post  = 80;        % post-retirement periods carried (~20 years; death prob trims mass)
N_j             = Params.T_retire + N_retired_post; % total ages in the finite-horizon problem
% N_j=252, paper only uses 389, but probability of surviving as far as age 120 is borderline 0, so I just trim it to age 85 as the max.
% [This is a paper about unemployment, what happens 20+ years after retirement is not something that needs modelling in detail.]
% [Also, toolkit does not yet have a way to kill off n_semiz in retirement, so involves a lot of unnecessary compute]

%% Parameters (Table 1)
Params.alpha   = 0.3;
Params.d_dep   = 0.01;        % quarterly depreciation
Params.beta    = 0.96^(1/4);
Params.omega   = 0.65;
Params.sigma   = 3.86;
Params.gamma0  = 0.27;
Params.gamma1  = 1.8;
Params.chi_hat = 0.088;
Params.n_threshold = 1/6;     % chi(n)=chi_hat if n>=1/6, else 0
Params.B_b     = 0.5;         % UI replacement ratio when eligible
Params.P       = 0.045;       % pension parameter
Params.n_kappa  = n_kappa;    % made available to SemiExoStateFn as a parameter
Params.n_status = n_status;   % made available to SemiExoStateFn as a parameter

% Prices and aggregates (initial guesses; updated by GE solve if used)
Params.w    = 1.0;
Params.r    = 0.04/4;         % quarterly net return on capital
Params.tau  = 0.124;          % labor tax rate balancing budget
Params.nbar = 0.34;           % avg labor intensity (enters UI income)

% Mandatory retirement indicator: 1 at j=T_retire (so j+1 is retired), else 0
Params.forceretire = zeros(1,N_j);
Params.forceretire(Params.T_retire:N_j) = 1;

% --- Age-dependent retention probability pi_j (placeholder profile) ----
% Should match Figure 1 panel (c): separation 1-pi_j ~ 12% at 23 -> ~3% at 65.
agevec = (1:N_j);
Params.pi_j = 1 - ( 0.03 + 0.09*exp(-(agevec-1)/40) );
Params.pi_j(Params.T_retire:N_j) = 1; % irrelevant past retirement

% --- Age-dependent death probability delta_j (placeholder) -------------
% Working ages: gentle increase from ~0.00025 to ~0.004 per quarter.
% Retirement: constant delta_R = 0.016 (~ life expectancy 17yrs at age 65).
Params.delta_R = 0.016;
delta_work = 0.00025 + (0.004-0.00025)*((1:Params.T_retire)-1)/(Params.T_retire-1);
delta_full = [delta_work, Params.delta_R*ones(1,N_retired_post)];
Params.sj  = 1 - delta_full;          % SURVIVAL prob, used as discount factor

% --- Human-capital schedule h(kappa) (placeholder, calibrate via NLSY) -
% Roughly hits Figure 1 panel (a) shape: from ~1.0 at kappa=1 to ~1.7 at kappa=10.
hgrid = [1.00, 1.10, 1.18, 1.25, 1.32, 1.38, 1.44, 1.50, 1.60, 1.70];
Params.h1=hgrid(1);  Params.h2=hgrid(2);  Params.h3=hgrid(3);
Params.h4=hgrid(4);  Params.h5=hgrid(5);  Params.h6=hgrid(6);
Params.h7=hgrid(7);  Params.h8=hgrid(8);  Params.h9=hgrid(9);
Params.h10=hgrid(10);

%% Grids
d_grid = gpuArray([linspace(0,0.85,n_n)'; linspace(0,0.95,n_s)']); % n then s
a_grid = gpuArray(20*linspace(0,1,n_a)'.^3);                       % assets, exp-spaced

kappa_grid  = (1:n_kappa)';
status_grid = (1:n_status)';
semiz_grid  = gpuArray([kappa_grid; status_grid]);

z_grid = []; pi_z = [];

%% Semi-exogenous setup
vfoptions.n_semiz     = n_semiz;
vfoptions.semiz_grid  = semiz_grid;
vfoptions.l_dsemiz    = 2;  % both d1=n and d2=s feed the semi-exo transitions (toolkit option name)
vfoptions.SemiExoStateFn = @(kappa,status,kappaprime,statusprime,n,s,pi_j,chi_hat,n_threshold,n_kappa,n_status,forceretire) ...
    PiguillemRuffoTrachter2026_SemiExoStateFn(kappa,status,kappaprime,statusprime,n,s,pi_j,chi_hat,n_threshold,n_kappa,n_status,forceretire);
% Need to tell simoptions too
simoptions.n_semiz     = vfoptions.n_semiz;
simoptions.semiz_grid  = vfoptions.semiz_grid;
simoptions.l_dsemiz    = vfoptions.l_dsemiz;
simoptions.SemiExoStateFn = vfoptions.SemiExoStateFn;
simoptions.d_grid=d_grid;

%% Return function
DiscountFactorParamNames = {'beta','sj'};
ReturnFn = @(n,s,aprime,a,kappa,status,w,r,tau,B_b,P,omega,sigma,gamma0,gamma1,nbar,h1,h2,h3,h4,h5,h6,h7,h8,h9,h10) ...
    PiguillemRuffoTrachter2026_ReturnFn(n,s,aprime,a,kappa,status,w,r,tau,B_b,P,omega,sigma,gamma0,gamma1,nbar,h1,h2,h3,h4,h5,h6,h7,h8,h9,h10);

%% vfoptions
vfoptions.divideandconquer=1;
vfoptions.gridinterplayer=1;
vfoptions.ngridinterp=50;
simoptions.gridinterplayer=vfoptions.gridinterplayer;
simoptions.ngridinterp=vfoptions.ngridinterp;

%% Solve value function
disp('Test solving ValueFnIter...'); 
vfoptions.verbose=1;
tic
[V,Policy]=ValueFnIter_Case1_FHorz(n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,pi_z,ReturnFn,Params,DiscountFactorParamNames,[],vfoptions);
toc
vfoptions.verbose=0;

%% Initial distribution at j=1
% Everyone born with a=0, kappa=1. Fraction (1-pi_1) start unemployed (status=2),
% the rest start employed (status=1).
jequalOneDist = zeros([n_a, n_semiz], 'gpuArray');
jequalOneDist(1,1,1) = Params.pi_j(1);       % employed at kappa=1, a=0
jequalOneDist(1,1,2) = 1-Params.pi_j(1);     % u(psi=1) at kappa=1, a=0
Params.mewj = ones(1,N_j)/N_j;                % equal age-weights; replace if want demographics
AgeWeightParamNames = {'mewj'};


disp('Test solving StationaryDist...'); 
tic
StationaryDist=StationaryDist_FHorz_Case1(jequalOneDist,AgeWeightParamNames,Policy,n_d,n_a,n_z,N_j,pi_z,Params,simoptions);
toc

%% FnsToEvaluate (inline)
FnsToEvaluate.assets       = @(n,s,aprime,a,kappa,status) a;
FnsToEvaluate.isemployed   = @(n,s,aprime,a,kappa,status) (status==1);
FnsToEvaluate.isunemployed = @(n,s,aprime,a,kappa,status) (status>=2 && status<=4);
FnsToEvaluate.search_if_u  = @(n,s,aprime,a,kappa,status) s*(status>=2 && status<=4);
FnsToEvaluate.nwork_if_e   = @(n,s,aprime,a,kappa,status) n*(status==1);
FnsToEvaluate.wage_if_e    = @(n,s,aprime,a,kappa,status,w,h1,h2,h3,h4,h5,h6,h7,h8,h9,h10) ...
    (status==1)*w*( (kappa==1)*h1+(kappa==2)*h2+(kappa==3)*h3+(kappa==4)*h4+(kappa==5)*h5 + ...
                    (kappa==6)*h6+(kappa==7)*h7+(kappa==8)*h8+(kappa==9)*h9+(kappa==10)*h10 );

%% Life-cycle profiles conditional on status
disp('Test solving LifeCycleProfiles...');
simoptions.conditionalrestrictions.employed   = @(n,s,aprime,a,kappa,status) (status==1);
simoptions.conditionalrestrictions.unemployed = @(n,s,aprime,a,kappa,status) (status>=2 && status<=4);

AgeConditionalStats = LifeCycleProfiles_FHorz_Case1(StationaryDist,Policy,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions);

% Assemble Figure 1 panels
work_j = 1:Params.T_retire;
age_years = 22 + work_j/4;            % calendar age in years (j=1 -> 23)
yrs_exp   = (work_j-1)/4;             % "years of experience" axis for panel (a)

% (a) wage by years of experience: model = E[w*h(kappa) | employed, age]
wage_by_age = AgeConditionalStats.employed.wage_if_e.Mean(work_j);

% (b) unemployment rate by age = mass_u / (mass_u + mass_e)
mass_e = AgeConditionalStats.isemployed.Mean(work_j);
mass_u = AgeConditionalStats.isunemployed.Mean(work_j);
unemp_by_age = mass_u ./ (mass_e + mass_u);

% (c) separation rate by age (calibration input)
sep_by_age = 1 - Params.pi_j(work_j);

% (d) job-finding rate by age = E[s | unemployed, age]
jobfind_by_age = AgeConditionalStats.unemployed.search_if_u.Mean(work_j);

% Plot Figure 1
figure('Name','Figure 1 (Draft Version, pre solving GE): Wages and employment (model)','Position',[100 100 1200 280]);

subplot(1,4,1)
plot(yrs_exp, wage_by_age,'b-','LineWidth',1.5)
xlabel('Years of experience'); ylabel('wage')
title('(a) Wages'); xlim([0 35]); grid on

subplot(1,4,2)
plot(age_years, unemp_by_age,'b-','LineWidth',1.5)
xlabel('Age'); ylabel('unemployment rate')
title('(b) Unemployment'); xlim([23 65]); grid on

subplot(1,4,3)
plot(age_years, sep_by_age,'b-','LineWidth',1.5)
xlabel('Age'); ylabel('separation rate')
title('(c) Separation rate'); xlim([23 65]); grid on

subplot(1,4,4)
plot(age_years, jobfind_by_age,'b-','LineWidth',1.5)
xlabel('Age'); ylabel('job-finding rate')
title('(d) Job-finding rate'); xlim([23 65]); grid on

sgtitle('Figure 1 (Draft Version, pre solving GE): Wages and employment (model output)')


%% General Eqm
% Solve {w, r, tau, nbar} jointly.
% GE conditions: K-market, H-market (firm FOCs), gov budget, nbar consistency.
if dogeneraleqm==1
    GEPriceParamNames = {'w','r','tau','nbar'};

    FnsToEvaluate_GE = FnsToEvaluate;
    FnsToEvaluate_GE.K = @(n,s,aprime,a,kappa,status) a;
    FnsToEvaluate_GE.H = @(n,s,aprime,a,kappa,status,h1,h2,h3,h4,h5,h6,h7,h8,h9,h10) ...
        (status==1)*n*( (kappa==1)*h1+(kappa==2)*h2+(kappa==3)*h3+(kappa==4)*h4+(kappa==5)*h5 + ...
                        (kappa==6)*h6+(kappa==7)*h7+(kappa==8)*h8+(kappa==9)*h9+(kappa==10)*h10 );
    FnsToEvaluate_GE.LaborIncome = @(n,s,aprime,a,kappa,status,w,h1,h2,h3,h4,h5,h6,h7,h8,h9,h10) ...
        (status==1)*w*n*( (kappa==1)*h1+(kappa==2)*h2+(kappa==3)*h3+(kappa==4)*h4+(kappa==5)*h5 + ...
                          (kappa==6)*h6+(kappa==7)*h7+(kappa==8)*h8+(kappa==9)*h9+(kappa==10)*h10 );
    FnsToEvaluate_GE.UIspend = @(n,s,aprime,a,kappa,status,w,B_b,nbar,h1,h2,h3,h4,h5,h6,h7,h8,h9,h10) ...
        (status==2 || status==3)*B_b*nbar*w*( (kappa==1)*h1+(kappa==2)*h2+(kappa==3)*h3+(kappa==4)*h4+(kappa==5)*h5 + ...
                                              (kappa==6)*h6+(kappa==7)*h7+(kappa==8)*h8+(kappa==9)*h9+(kappa==10)*h10 );
    FnsToEvaluate_GE.PensionSpend = @(n,s,aprime,a,kappa,status,w,P) (status==5)*P*w;
    FnsToEvaluate_GE.EmpMass = @(n,s,aprime,a,kappa,status) (status==1);
    FnsToEvaluate_GE.NofEmp = @(n,s,aprime,a,kappa,status) n*(status==1);

    GeneralEqmEqns.KHratio_w  = @(w,K,H,alpha)  w - (1-alpha)*(K/H)^alpha;
    GeneralEqmEqns.KHratio_r  = @(r,K,H,alpha,d_dep) r - (alpha*(K/H)^(alpha-1) - d_dep);
    GeneralEqmEqns.Budget     = @(tau,LaborIncome,UIspend,PensionSpend) tau*LaborIncome - UIspend - PensionSpend;
    GeneralEqmEqns.NbarCons   = @(nbar,NofEmp,EmpMass) nbar - NofEmp/EmpMass;

    heteroagentoptions.verbose = 1;
    [p_eqm,GEcondn] = HeteroAgentStationaryEqm_Case1_FHorz(jequalOneDist,AgeWeightParamNames,n_d,n_a,n_z,n_semiz,0,N_j,[],pi_z,d_grid,a_grid,z_grid,ReturnFn,FnsToEvaluate_GE,GeneralEqmEqns,Params,DiscountFactorParamNames,[],[],[],GEPriceParamNames,heteroagentoptions,simoptions,vfoptions);

    fprintf('GE: w=%.4f, r=%.4f, tau=%.4f, nbar=%.4f\n', p_eqm.w, p_eqm.r, p_eqm.tau, p_eqm.nbar);

    for pp=1:length(GEPriceParamNames)
        Params.(GEPriceParamNames{pp})=p_eqm.(GEPriceParamNames{pp});
    end
end


%% Produce the actual Figure 1
[V,Policy]=ValueFnIter_Case1_FHorz(n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,pi_z,ReturnFn,Params,DiscountFactorParamNames,[],vfoptions);
StationaryDist=StationaryDist_FHorz_Case1(jequalOneDist,AgeWeightParamNames,Policy,n_d,n_a,n_z,N_j,pi_z,Params,simoptions);
AgeConditionalStats = LifeCycleProfiles_FHorz_Case1(StationaryDist,Policy,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions);

% Assemble Figure 1 panels
work_j = 1:Params.T_retire;
age_years = 22 + work_j/4;            % calendar age in years (j=1 -> 23)
yrs_exp   = (work_j-1)/4;             % "years of experience" axis for panel (a)

% (a) wage by years of experience: model = E[w*h(kappa) | employed, age]
wage_by_age = AgeConditionalStats.employed.wage_if_e.Mean(work_j);

% (b) unemployment rate by age = mass_u / (mass_u + mass_e)
mass_e = AgeConditionalStats.isemployed.Mean(work_j);
mass_u = AgeConditionalStats.isunemployed.Mean(work_j);
unemp_by_age = mass_u ./ (mass_e + mass_u);

% (c) separation rate by age (calibration input)
sep_by_age = 1 - Params.pi_j(work_j);

% (d) job-finding rate by age = E[s | unemployed, age]
jobfind_by_age = AgeConditionalStats.unemployed.search_if_u.Mean(work_j);

% Plot Figure 1
figure(1);
figure('Name','Figure 1: Wages and employment (model)','Position',[100 100 1200 280]);

subplot(1,4,1)
plot(yrs_exp, wage_by_age,'b-','LineWidth',1.5)
xlabel('Years of experience'); ylabel('wage')
title('(a) Wages'); xlim([0 35]); grid on

subplot(1,4,2)
plot(age_years, unemp_by_age,'b-','LineWidth',1.5)
xlabel('Age'); ylabel('unemployment rate')
title('(b) Unemployment'); xlim([23 65]); grid on

subplot(1,4,3)
plot(age_years, sep_by_age,'b-','LineWidth',1.5)
xlabel('Age'); ylabel('separation rate')
title('(c) Separation rate'); xlim([23 65]); grid on

subplot(1,4,4)
plot(age_years, jobfind_by_age,'b-','LineWidth',1.5)
xlabel('Age'); ylabel('job-finding rate')
title('(d) Job-finding rate'); xlim([23 65]); grid on

sgtitle('Figure 1: Wages and employment (model output)')


%% ----------------------------------------------------------------------
%  Section 4 / Figure 3: optimal UI exercise (sketch of how to do it)
%  ----------------------------------------------------------------------
%  The exercise sweeps a 2-D grid of UI policies (B, psi_max) and finds the
%  welfare-maximising point. Welfare is evaluated at birth:
%       W = (1-u_1)*V^e_1(a=0,kappa=1) + u_1*V^u_1(a=0,kappa=1,psi=1)
%  and reported in CEV terms relative to the argmax:
%       CEV = (W^policy / W^best)^(1/((1-omega)*(1-sigma))) - 1.
%
%  Per-grid-point cost = ONE full GE solve (HeteroAgentStationaryEqm above).
%
%  Steps to add to this file:
%  1) Refactor the status state so psi_max is variable. Currently n_status=5
%     hard-codes psi_max=2 (statuses 2,3,4 = eligible). To sweep up to psi_max=6,
%     set n_status = psi_max_grid_max + 3 and let B(status) be a status-keyed
%     vector (Params.B_status) that is B_rep for eligible statuses and 0 past
%     that. Replace Params.B_b in ReturnFn with that vector lookup.
%  2) Define the policy grids, e.g.
%         B_grid       = 0:0.1:1.5;     % replacement ratios, ~16 points
%         psimax_grid  = 1:6;            % potential durations in quarters, 6 points
%     Paper's Figure 3(a) uses roughly 20 x 5 = 100 GE solves.
%  3) Outer loop:
%         W = zeros(numel(B_grid), numel(psimax_grid));
%         for ib = 1:numel(B_grid)
%             for id = 1:numel(psimax_grid)
%                 % rebuild Params.B_status from (B_grid(ib), psimax_grid(id))
%                 % WARM-START prices from previous (ib,id) result (big speed-up)
%                 % call HeteroAgentStationaryEqm_Case1_FHorz -> p_eqm
%                 % update Params with p_eqm
%                 % call ValueFnIter once at the eqm prices
%                 % read V(1,1,1,j=1) and V(1,1,2,j=1)
%                 W(ib,id) = (1-Params.pi_j(1))*V_e1 + (1-Params.pi_j(1))... ;
%             end
%         end
%  4) Find argmax: [Wbest, idx] = max(W(:));  [ib*, id*] = ind2sub(size(W), idx).
%  5) CEV = (W / Wbest).^(1/((1-Params.omega)*(1-Params.sigma))) - 1;
%     surf(psimax_grid, B_grid, CEV) reproduces Figure 3(a).
%  6) For panels (b) and (c) (PE overlays): re-run the same grid points with
%     prices FROZEN at the calibrated baseline (skip the GE outer loop, just
%     do VFI + welfare). That's ~20 extra PE evaluations.
%
%  Warm-starting prices between adjacent grid points cuts ~half the GE outer
%  iterations; tightening the GE tolerance only at the candidate optimum saves
%  more. 

