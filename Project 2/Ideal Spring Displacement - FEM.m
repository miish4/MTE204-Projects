% gauss-seidel w/ relaxation for project 2, questio1 ===
% solves A*x = b iteratively; w is the relaxation factor 
% w < 1 under-relaxation, w = 1 standard gauss-seidel, w > 1 over-relaxation
clear; 
clc;

es = 0.05;          % stopping criteria: max approx. relative error (%)
maxIter = 200;      % iteration limit

% matrix setup   

% A - global stiffness matrix 
A = [0.75 -0.5 0 0 0;  
    -0.5 2.0 -1.5 0 0;
    0 -1.5 2.25 -0.75 0;
    0 0 -0.75 1.75 -1;
    0 0 0 -1 1];

% b - source term vector
b = [0; 0; 0; 0; 2];

[A, b] = pivot_rows(A, b, 'zero'); % swap only if a diagonal entry is zero
U0 = 2 * ones(length(b), 1);       % initial guess
ws = [0.5 0.8 1.0 1.02 1.1];       % relaxation factors to compare 

% grab the converged U vector (nodes 2 to 6) from run_case 
U_reduced = run_case('Question 1', A, b, U0, ws, es, maxIter);

% reconstruct full displacement vector 
U_full = [0; U_reduced];
nodes = 1:6;  

% plot: displacement vs. node number 
figure;
plot(nodes, U_full, '-o', 'LineWidth', 2, 'MarkerSize', 7, 'MarkerFaceColor', 'r');
grid on;
xlabel('Node Number');
ylabel('Displacement (m)');
title('Nodal Displacements (Nodes 1 to 6)');
xticks(1:6);

% local functions - - -

% runs gauss-seidel for each w and prints a summary table 
function U_final = run_case(name, A, b, U0, ws, es, maxIter)
    U_final = []; % initialize in case nothing converges 
    
    fprintf('\n==== %s ====\n', name);
    fprintf(' w | iterations | converged | final error (%%)\n');
    fprintf('--------------------\n');

    for j = 1:length(ws)
        w = ws(j);
        [U, iters, conv, errHist] = gauss_seidel_relax(A, b, U0, w, es, maxIter);
        fprintf('%5.2f | %4d | %d | %.3g\n', w, iters, conv, errHist(end));
        
        % only print solution if this w converged 
        if conv 
           fprintf('   U = [%s]\n', num2str(U', '%.4f   '));

           U2 = U(1);   % extract U2, the 2nd element of U
            
           % pass U2 into wall reaction force function (refer to bottom) 
           spring_end = wall_reaction_force(U2);
           fprintf(' Calculated wall reaction force at left boundary (R1 at U1 = 0): %.4f kN\n', spring_end);
           
           U_final = U; % overwrites with the latest converged U 
        end 
    end
end 

% gauss-seidel sweep w/ relaxation weighting w 
function [x, iters, converged, errHist] = gauss_seidel_relax(A, b, x0, w, es, maxIter)
    n = length(b);
    x = x0;
    converged = false; 
    errHist = zeros(maxIter, 1);        % approx. relative error at each iteration 

    for iters = 1:maxIter 
        x_old = x;                      % save previous iteration

        % one sweep: solve eq i for x(i), using newest values available 
        for i = 1:n
            % off-diagonal terms (left: new values, right: old values)
            sigma = A(i,1:i-1) * x(1:i-1) + A(i, i+1:n) * x(i+1:n);
            x_gs = (b(i) - sigma) / A(i, i);            % standard gauss-seidel value 
            x(i) = w * x_gs + (1-w) * x_old(i);         % relaxed (weighted) update
        end

        % approx. relative error (%): largest change over all unknowns 
        ea = max(abs((x-x_old) ./ (x + eps))) * 100; 
        errHist(iters) = ea;

        if ea < es                      % converged
            converged = true;
            break;
        end
        if ~isfinite(ea) || ea > 1e10   % diverging, stop early 
            break;
        end 

        errHist = errHist(1:iters);     % drop unused entries (covers every exit path) 
    end
end 

% row swapping (partial pivoting) to get rid of zeroes on the diagonal 
% 'zero' : swap only when A(k,k) is zero
% 'max' : always move largest |entry| of column k onto the diagonal 

function [A, b] = pivot_rows(A, b, mode)
    n = length(b);
    for k = 1:n
        % in 'zero' mode, skip columns whose diagonal is already nonzero 
        if strcmp(mode, 'zero') && abs(A(k,k)) > eps
            continue;
        end
        
        [~, p] = max(abs(A(k:n, k)));       % row w/ largest entry in column k 
        p = p + k - 1;                      % convert to full-matrix row index
        
        if p ~= k
            A([k, p], :) = A([p k], :);     % swap rows of A 
            b([k, p]) = b([p, k]);          % swap same rows of b 
            fprintf('Pivoting: swapped rows %d and %d\n', k, p);
        end
    end
    
    % safety check: stop if pivoting could not fix the diagonal 
    if any(abs(diag(A)) < eps)
        error('zero remains on the diagonal after pivoting.')
    end
end

function spring_1 = wall_reaction_force(U2)
    % from element 1 / row 1 analysis:
    % -0.25 * U2 = R1 
    % rearranging to solve for spring_end: 
      
    spring_1 = -0.25 * (U2);
end
