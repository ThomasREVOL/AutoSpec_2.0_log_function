function out = lanczos_extremal_ritz(A, m, k, v0, opts)
%LANCZOS_EXTREMAL_RITZ  Extremal eigenvalue approximations via plain Lanczos (no reorth).
%
%   Standard problem:
%       A x = lambda x
%
%   Generalized problem (when opts.generalized = true):
%       A x = lambda B x
%   using only opts.Binv (i.e., access to B^{-1}).
%
%   out = lanczos_extremal_ritz(A, m)
%   out = lanczos_extremal_ritz(A, m, k, v0, opts)
%
% Inputs
%   A    : symmetric matrix (n x n) OR function handle y = A(x)
%   m    : number of Lanczos iterations (m >= 2 recommended)
%   k    : number of eigenvalues at each end (default 20)
%   v0   : starting vector (default randn(n,1))
%   opts : struct with optional fields:
%          .n                : dimension n (required if A is a function handle)
%          .tol_break        : breakdown tolerance for beta (default 0)
%          .return_T         : true to return T (default false)
%          .return_Q         : true to return Q basis (default false)
%          .force_symmetrize : if A is matrix, use (A+A')/2 (default false)
%
%          Generalized mode:
%          .generalized        : true/false, solve A x = lambda B x (default false)
%          .Binv               : matrix or function handle y = Binv(x), representing B^{-1}
%          .force_symmetrize_Binv : if Binv is a matrix, use (Binv+Binv')/2 (default false)
%
% Outputs (struct out)
%   out.theta_small : min(k,m) smallest Ritz values (ascending)
%   out.res_small   : residual estimates / norms for theta_small
%   out.theta_large : min(k,m) largest  Ritz values (descending)
%   out.res_large   : residual estimates / norms for theta_large
%   out.alpha       : diagonal entries of T_m
%   out.beta        : subdiagonal entries beta_1..beta_{m-1}, plus beta_m in out.beta_next
%   out.beta_next   : last beta (beta_m)
%   out.iters       : number of Lanczos steps actually performed
%   out.info        : diagnostic string
%   out.T           : (optional) tridiagonal matrix
%   out.Q           : (optional) Lanczos basis vectors
%   out.mode        : 'standard' or 'generalized_Binv_only'
%
% Notes
%   - No re-orthogonalization is performed.
%   - In generalized mode, this runs Lanczos on K = A*B^{-1} in the
%     B^{-1}-inner product <u,v>_{B^{-1}} = u' * B^{-1} * v.
%   - In generalized mode, if return_Q=true, then out.Q is the Lanczos basis
%     in the z-variable, where z = Bx. Approximate generalized eigenvectors
%     are x = B^{-1} z.
%   - If return_Q=false in generalized mode, residual estimates are the usual
%     Lanczos estimates in the B^{-1}-norm, not exact Euclidean residual norms.
%
% Example (generalized, matrix Binv)
%   n = 1000;
%   A = sprandsym(n,0.01,1e-2,1); A = (A+A')/2;
%   B = sprandsym(n,0.01,1e-2,1); B = (B+B')/2 + speye(n);
%   Binv = inv(B);
%   opts = struct('generalized',true,'Binv',Binv,'return_Q',true);
%   out = lanczos_extremal_ritz(A, 100, 10, [], opts);

    if nargin < 3 || isempty(k),  k = 20; end
    if nargin < 5, opts = struct(); end

    if ~isfield(opts, 'tol_break'),              opts.tol_break = 0; end
    if ~isfield(opts, 'return_T'),               opts.return_T = false; end
    if ~isfield(opts, 'return_Q'),               opts.return_Q = false; end
    if ~isfield(opts, 'force_symmetrize'),       opts.force_symmetrize = false; end
    if ~isfield(opts, 'generalized'),            opts.generalized = false; end
    if ~isfield(opts, 'force_symmetrize_Binv'),  opts.force_symmetrize_Binv = false; end

    generalized = logical(opts.generalized);

    %% Setup A
    is_handle_A = isa(A, 'function_handle');

    if is_handle_A
        if ~isfield(opts, 'n') || isempty(opts.n)
            error('If A is a function handle, set opts.n to the dimension.');
        end
        n = opts.n;
        Afun = A;
    else
        [n1,n2] = size(A);
        if n1 ~= n2, error('A must be square.'); end
        n = n1;
        if opts.force_symmetrize
            A = (A + A')/2;
        end
        Afun = @(x) A*x;
    end

    %% Setup Binv if generalized
    Binvfun = [];
    if generalized
        if ~isfield(opts, 'Binv') || isempty(opts.Binv)
            error('In generalized mode, opts.Binv must be provided.');
        end

        Binv = opts.Binv;
        if isa(Binv, 'function_handle')
            Binvfun = Binv;
        else
            [nB1,nB2] = size(Binv);
            if nB1 ~= nB2, error('opts.Binv must be square.'); end
            if nB1 ~= n
                error('A and opts.Binv must have the same dimension.');
            end
            if opts.force_symmetrize_Binv
                Binv = (Binv + Binv')/2;
            end
            Binvfun = @(x) Binv*x;
        end
    end

    %% Starting vector
    if nargin < 4 || isempty(v0)
        v0 = randn(n,1);
    else
        if numel(v0) ~= n, error('v0 has wrong dimension.'); end
        v0 = v0(:);
    end

    m = min(m, n);
    k = min(k, m);

    alpha = zeros(m,1);
    beta  = zeros(max(0,m-1),1);

    storeQ = opts.return_Q;
    if storeQ
        Q = zeros(n, m);
    else
        Q = [];
    end

    %% Normalize start
    if generalized
        z0 = Binvfun(v0);
        b0sq = real(v0' * z0);
        if b0sq <= 0
            error('In generalized mode, v0''*Binv*v0 must be positive.');
        end
        b0 = sqrt(b0sq);
    else
        b0 = norm(v0);
        if b0 == 0
            error('Starting vector v0 must be nonzero.');
        end
    end

    q = v0 / b0;
    q_prev = zeros(n,1);
    beta_prev = 0;

    beta_next = NaN;
    iters_done = 0;
    info = "OK";

    %% Lanczos loop
    for j = 1:m
        if storeQ
            Q(:,j) = q;
        end

        if generalized
            % Lanczos for K = A*Binv in the Binv-inner product
            z  = Binvfun(q);      % z = B^{-1} q
            Az = Afun(z);         % K q = A(B^{-1} q)

            w = Az - beta_prev*q_prev;
            alpha(j) = real(z' * Az);   % = q' * Binv * (A*Binv*q)
            w = w - alpha(j)*q;

            if storeQ
                q2 = Binvfun(w);
                w = w - Q(:,1:j)*(q2'*Q(:,1:j))';
            end
            zw = Binvfun(w);
            b2 = real(w' * zw);
            if b2 < 0 && abs(b2) <= 100*eps
                b2 = 0;
            end
            if b2 < 0
                error(['Encountered negative Binv-norm squared during Lanczos. ', ...
                       'Check that opts.Binv represents an SPD operator.']);
            end
            b = sqrt(b2);
        else
            w = Afun(q) - beta_prev*q_prev;
            alpha(j) = real(q' * w);
            w = w - alpha(j)*q;
            if storeQ
                w = w - Q(:,1:j)*(w'*Q(:,1:j))';
            end
            b = norm(w);
        end

        iters_done = j;

        if j < m
            beta(j) = b;
        else
            beta_next = b;
        end

        % Breakdown / early termination
        if b <= opts.tol_break
            info = "Lanczos breakdown/termination (beta ~ 0).";
            beta_next = 0;
            alpha = alpha(1:j);
            beta  = beta(1:max(0,j-1));
            if storeQ
                Q = Q(:,1:j);
            end
            m_eff = j; %#ok<NASGU>
            break;
        end

        if j < m
            q_prev = q;
            q = w / b;
            beta_prev = b;
        else
            m_eff = m; %#ok<NASGU>
        end
    end

    %% Build tridiagonal T
    mT = numel(alpha);
    if mT == 1
        T = alpha(1);
    else
        T = diag(alpha) + diag(beta(1:mT-1),1) + diag(beta(1:mT-1),-1);
    end

    %% Ritz values/vectors of T
    [S,D] = eig(T, 'vector');
    [Dasc,  idxAsc]  = sort(D, 'ascend');
    [Ddesc, idxDesc] = sort(D, 'descend');

    %% Residual estimates
    if mT >= 1
        emT = zeros(mT,1); emT(end) = 1;
        tailAsc  = abs(emT' * S(:, idxAsc(1:k)));
        tailDesc = abs(emT' * S(:, idxDesc(1:k)));
        res_small = abs(beta_next) * tailAsc(:);
        res_large = abs(beta_next) * tailDesc(:);
    else
        res_small = [];
        res_large = [];
    end

    %% If requested, compute exact Euclidean residual norms for returned Ritz pairs
    if storeQ
        Y = Q * S;   % Ritz vectors in the z-variable

        if generalized
            % x = B^{-1} z, residual is A*x - theta*z
            X  = Binvfun(Y);
            AX = Afun(X);
            RY = AX - Y .* reshape(D.', 1, []);
            BinvRY = Binvfun(RY);

        else
            AY = Afun(Y);
            RY = AY - Y .* reshape(D.', 1, []);
            BinvRY = RY;
        end

        %res_all = vecnorm(RY, 2, 1).';
        res_all = sqrt(max(real(sum(conj(RY).*BinvRY, 1)), 0)).';



        res_small = res_all(idxAsc(1:k));
        res_large = res_all(idxDesc(1:k));
    end

    %% Output
    out = struct();
    out.theta_small = Dasc(1:k);
    out.res_small   = res_small;
    out.theta_large = Ddesc(1:k);
    out.res_large   = res_large;

    out.alpha = alpha(:);
    out.beta  = beta(:);
    out.beta_next = beta_next;
    out.iters = iters_done;
    out.info  = char(info);

    if generalized
        out.mode = 'generalized_Binv_only';
    else
        out.mode = 'standard';
    end

    if opts.return_T
        out.T = T;
    end
    if storeQ
        out.Q = Q;
    end
end