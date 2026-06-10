function F=PiguillemRuffoTrachter2026_ReturnFn(n,s,aprime,a,kappa,status,w,r,tau,B_b,P,omega,sigma,gamma0,gamma1,nbar,h1,h2,h3,h4,h5,h6,h7,h8,h9,h10)
% Return function for Piguillem-Ruffo-Trachter (2026)
% Decisions: n (labor intensity), s (search effort)
% Endogenous state: a (assets, with aprime the next period's choice)
% Semi-exo states: kappa (job ladder, integer 1..10), status (1=e, 2=u_psi1, 3=u_psi2, 4=u_psinb, 5=R)

% Map kappa index to human-capital level h(kappa)
if kappa==1, hk=h1;
elseif kappa==2, hk=h2;
elseif kappa==3, hk=h3;
elseif kappa==4, hk=h4;
elseif kappa==5, hk=h5;
elseif kappa==6, hk=h6;
elseif kappa==7, hk=h7;
elseif kappa==8, hk=h8;
elseif kappa==9, hk=h9;
else, hk=h10;
end

F=-Inf;

if status==1
    % Employed: chooses n; consumption from labor income net of tax
    c=(1+r)*a + n*hk*w*(1-tau) - aprime;
    if c>0
        F=(((1-n)^omega * c^(1-omega))^(1-sigma))/(1-sigma);
    end
elseif status==2 || status==3
    % Unemployed and eligible for UI (psi in {1,2}); chooses s
    c=(1+r)*a + B_b*nbar*hk*w*(1-tau) - aprime;
    if c>0 && s<1
        F=(c^((1-omega)*(1-sigma)))/(1-sigma) - gamma0*((1-s)^(1-gamma1))/abs(1-gamma1);
    end
elseif status==4
    % Unemployed with no benefit (psi>=3); chooses s
    c=(1+r)*a - aprime;
    if c>0 && s<1
        F=(c^((1-omega)*(1-sigma)))/(1-sigma) - gamma0*((1-s)^(1-gamma1))/abs(1-gamma1);
    end
elseif status==5
    % Retired: pension P*w, no labor/search
    c=(1+r)*a + P*w - aprime;
    if c>0
        F=(c^((1-omega)*(1-sigma)))/(1-sigma);
    end
end

end
