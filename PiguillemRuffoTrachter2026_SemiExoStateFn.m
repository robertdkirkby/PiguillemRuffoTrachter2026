function prob=PiguillemRuffoTrachter2026_SemiExoStateFn(kappa,status,kappaprime,statusprime,n,s,pi_j,chi_hat,n_threshold,n_kappa,n_status,forceretire)
% Joint transition probability for (kappa, status) given choices (n, s) and age.
%
% kappa  : current rung on job ladder, integer in 1..n_kappa
% status : 1=e, 2=u(psi=1), 3=u(psi=2), 4=u(psi>=3), 5=R
% n      : labor intensity choice (relevant only when status==1)
% s      : search effort choice (relevant only when status in {2,3,4})
% pi_j   : age-dependent retention probability (1 minus separation prob)
% forceretire : 1 if j>=T_retire (mandatory retirement next period), 0 otherwise


prob_kappa=-1; % placeholder to keep gpu happy, one that will error if not replaced
prob_status=-1; % placeholder to keep gpu happy, one that will error if not replaced

% --- kappa transition probability (given status and n) ------------------
% kappa advances only when employed AND working enough (n>=n_threshold)
if status==1 && n>=n_threshold && kappa<n_kappa
    if kappaprime==kappa+1
        prob_kappa=chi_hat;
    elseif kappaprime==kappa
        prob_kappa=1-chi_hat;
    else
        prob_kappa=0;
    end
else
    if kappaprime==kappa
        prob_kappa=1;
    else
        prob_kappa=0;
    end
end

% --- status transition probability --------------------------------------
if forceretire==1
    % Mandatory retirement: everyone goes to R, kappa frozen
    if statusprime==n_status   % status 5 = R
        prob_status=1;
    else
        prob_status=0;
    end
elseif status==1                % employed
    if statusprime==1
        prob_status=pi_j;
    elseif statusprime==2       % go to u(psi=1)
        prob_status=1-pi_j;
    else
        prob_status=0;
    end
elseif status==2                % u(psi=1)
    if statusprime==1
        prob_status=s;
    elseif statusprime==3       % go to u(psi=2)
        prob_status=1-s;
    else
        prob_status=0;
    end
elseif status==3                % u(psi=2)
    if statusprime==1
        prob_status=s;
    elseif statusprime==4       % go to u(psi>=3), no benefit
        prob_status=1-s;
    else
        prob_status=0;
    end
elseif status==4                % u(psi>=3)
    if statusprime==1
        prob_status=s;
    elseif statusprime==4
        prob_status=1-s;
    else
        prob_status=0;
    end
elseif status==5                % R, absorbing
    if statusprime==5
        prob_status=1;
    else
        prob_status=0;
    end
end

prob=prob_kappa*prob_status;

end
