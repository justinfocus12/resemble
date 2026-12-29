---
title: "```Resemble.jl``` design overview"
bibliography: references.bib
header-includes:
- \usepackage{mathrsfs}
- \usepackage{amsmath}
- \usepackage{amssymb}
---

This document accompanies the preprint "Rare event sampling in Weather and Climate", describing the design of the code base in more detail. The repository, ```Resemble.jl```, is still under construction and the details will evolve. Nonetheless, we believe it is helpful to lay out the ideas here along with the release of the manuscript. 

One can view an algorithm of the form discussed in the manuscript as a \emph{state machine} [@Seshia2017introduction], a formal model of computation that is useful for reasoning about software. A physical dynamical system is one kind of state machine, where the state $X(t)$ evolves in time according to a flow map $\Phi$ that maps an earlier state to a later state: $X(t)=\Phi[t,t_0]X(t_0)$. An algorithm in \texttt{Resemble.jl} is another kind of state machine, where the state $\mathscr{E}(n)$ is an ensemble of finite trajectories $\{X^i(t)\}_{i=1}^n$. It evolves over \emph{algorithmic} time $n$ according to an update rule $\Psi:\mathscr{E}(n)\mapsto\mathscr{E}(n+1)$ that adds one new trajectory, usually by splitting existing trajectories. One could add multiple trajectories in batches, but any parallel algorithm can be expressed serially, and for simplicity we adhere to the serial formulation, so that $n$ is the number of trajectories so far. 


\subsubsection{\texttt{Resemble.jl} type system}

The package defines several core data types for encapsulating the state of an ensemble and the rules for growing it. Each run of a rare event algorithm creates one instance of each of these four data types: 
\begin{align*}
    \mathscr{E}&:\texttt{Ensemble}\\
    \Psi&:\texttt{AbstractAlgoParams}\\
    \mathscr{S}&:\texttt{AbstractScorecard}\\
    \Phi&:\texttt{AbstractPhysicsParams},
\end{align*}
where ``$x:\texttt{T}$'' means ``$x$ is an instance of type \texttt{T}'', for example $\pi:\texttt{Real}$ and $\frac{22}{7}:\texttt{Rational}<:\texttt{Real}$, with ``${<:}$'' denoting subtype. 

The four types at the core of \texttt{Resemble.jl} are defined as:

\begin{enumerate}
    \item $\mathscr{E}:\texttt{Ensemble}$ tracks the relationships between ensemble members. $\mathscr{E}$ stores two fields: (i) a directed acyclic graph $\mathscr{G}$ imported from \texttt{Graphs.jl} (a widely-used \texttt{Julia} graph package), where a node represents a trajectory and a directed edge points from a parent to a child; and (ii) a list of per-node metadata $\mathscr{M}:\texttt{EnsembleMember}$, which itself has three fields. The initial and terminal times $s_{\text{init}}$ and $s_{\text{term}}$ are both integers, enforced for the purpose of tracking trajectory lifetimes. If the system's ``native'' time is dimensional, the physical parameters $\Phi$ can provide the conversion factor. The third field of $\mathscr{M}:\texttt{EnsembleMember}$ is a structure $\mathscr{F}:\texttt{AbstractMemberFDIC}$ containing any other  informaton needed to run the integration, such as forcing, directories, and initial conditions. \texttt{Resemble.jl} does not specify the fields of \texttt{AbstractMemberFDIC}, but leaves it as an \emph{abstract data type} (conventionally implied by the prefix \texttt{Abstract}), because different dynamical systems will have very different data-formatting needs. A full trajectory of the TBH equation can be held in active memory, but a full GCM run cannot. Therefore, any user applying RES to their own dynamical system needs to specify a suitable concrete subtype of \texttt{AbstractMemberFDIC}.
    \item $\Phi:\texttt{AbstractPhysicsParams}$ specifies the dynamical evolution rule of the trajectory $X(t)\in\mathcal{X}$ (overloading our earlier use of $\Phi$ to mean the flow map, but either version holds exactly the same information). For the TBH equation, $\mathcal{X}=\mathbb{R}^{2K+1}$ where $K$ is the truncation wavenumber, or equivalently $\mathbb{C}^{2K+1}$ subject to the constraints $u_{-k}=u_k^*$. The TBH equation's $\Phi$ is the dynamics of Eqs. (5,6) of the manuscript, together with the numerical procedure for timestepping a state $x\in\mathcal{X}$, \emph{and perturbing it stochastically}. In our TBH experiments, we perturb the phases of only a few wavenumbers, by only a small fractional amount:
    \begin{align}
        \widehat{u}_k\to \widehat{u}_k\exp(i\delta\phi_k) \text{ for }k\in\{6,7\}
    \end{align}
    where the phase perturbation $\delta\phi_k\sim\text{Unif}[-\frac{2\pi}{50},\frac{2\pi}{50}]$. This form deliberately avoids changing the total energy or momentum (important invariants of the TBH system) discontinously. One could be more flexible and, for example, include a white-noise forcing in the intrinsic dynamics, which augments $\mathcal{X}$ with a random number generator, and a perturbation amounts to changing a seed.
    \item $\Psi:\texttt{AbstractAlgoParams}$ determines the algorithm. We have already defined subtypes \texttt{DirectSimulationParams}, \texttt{DiffusionMonteCarloParams}, and \texttt{MultilevelSplittingParams}, and users may define others. Each of these subtypes has a different set of fields. For example, DMC has a schedule given by a sequence of increasing resampling times $\{t_1,t_2,\hdots\}$ and an aggressiveness controlled by the inverse-temperature parameter $\beta$ to multiply the score function inside the exponential. TEAMS, by contrast, has a ``schedule'' controlled by the advance split time parameter $A$ and the fraction $\kappa$ of ensemble members eliminated with each level-raising. We have implemented several variants of \texttt{MultilevelSplitting}, not as further subtypes (\texttt{Julia} data types do not have inheritance the way that \texttt{Python} objects do), but as specified by a field $\mathscr{R}:\texttt{NextSplitRule}$ controlling how to define levels and when to split trajectories. One can set the levels in advance or adaptively, and either raise levels steadily or cycle through levels repeatedly. Still, all MS algorithms share the same family tree structure with all members having the same terminal time, hence our decision to make \texttt{MultilevelSplitting} the appropriate level of abstraction.
    \item $\mathscr{S}:\texttt{AbstractScorecard}$ is a convenient container for the subset of information from $\mathscr{E}$ needed to evaluate $\Psi(\mathscr{E})$, that is, to choose which parent to split next and when to do so. Often the trajectories $X^i\in\mathcal{E}$ carry some metadata like weights, scores, what perturbation they were created with, and low-dimensional observable functions that the splitting rule $\Psi$ uses for deciding where to split next. Although $\Psi$ is technically computable directly from $\mathscr{E}$, it usually needs a tiny subset of the vast data contained in $\mathscr{E}$, and furthermore in practical applications trajectories are usually stored in a database not intended for frequent reading and writing. It is therefore useful to track the splitting-relevant data in a ``scorecard'' $\mathscr{S}(n)$ that extracts the relevant observables from $X^{n+1}(t)$ immediately when it runs, updates to $\mathscr{S}(n+1)$, and remains in active memory as the algorithm proceeds to the $(n+1)$th step while $X^{n+1}$ is written to disk. We think of $\Psi$ as a decision-making function of $\mathscr{S}(n)$, which in turn is an observable function of $\mathscr{E}(n)$.
\end{enumerate}

To summarize, the main task in implementing a rare event algorithm is to define subtypes of the abstract types above in the following manner, with MS on the TBH equation as an example.
\begin{align*}
    \Psi
    &\mathrel{:}
    \texttt{MultilevelSplittingParams}
    \mathrel{<:}
    \texttt{AbstractAlgoParams}\\
    \{
    &\text{advance split time, \#levels, per-level killing fraction, ...}
    \}\\
    \mathscr{S}
    &\mathrel{:}
    \texttt{MultilevelSplittingScorecard}
    \mathrel{<:}
    \texttt{AbstractScorecard}\\
    \{
    &\text{Score function peak values, peak timings, current generation, ...}
    \})\\
    \Phi
    &\mathrel{:}
    \texttt{TBHMultilevelSplittingPhysicsParams}
    \mathrel{<:}
    \texttt{AbstractPhysicsParams}\\
    \{
    &\text{truncation wavenumber, timestep,}\\
    &\text{sampling rate (continuous-to-discrete conversion factor),}\\
    &\text{diffusion and hyperviscosity coefficients},\\
    &\text{wavenumbers and magnitudes of perturbation,}
    \}\\
    \mathscr{F}
    &:\texttt{TBHMultilevelSplittingFDIC}<:\texttt{AbstractMemberFDIC}\\
    \{
    &\text{Filenames for initial and terminal conditions and trajectory},\\
    &\text{perturbation sequence and timings, ...}
    \}
\end{align*}

Note where each data structure and its instances are constant or variable. $\Psi$ and $\mathscr{S}$ are already concrete types defined in \texttt{Resemble.jl}, only defining the algorithm while remaining agnostic to the dynamics. The \texttt{Ensemble} type is agnostic to both algorithm and dynamics. But the dynamics-dependent structures $\Phi$ and $\mathscr{F}$ might not be agnostic to the algorithm that runs them; one may want to perturb differently in DMC vs. MS. Moreover, one has to format $\Phi$ to interoperate with some generic functions defined in \texttt{MultilevelSplitting.jl}, such as ``evaluate the score function on the new member''. The code for $\Psi$ and $\mathscr{S}$ is therefore the same for a fixed algorithm on different systems, whereas the code for $\Phi$ and $\mathscr{F}$ change with both algorithm and system. But after the code is written and the run begins, the instances of $\Psi$ and $\Phi$ are static algorithmic parameter sets that stay fixed throughout the run, while $\mathscr{E}(n)$ and scorecard $\mathscr{S}(n)$ update as the ensemble grows. 

We intend these data structures to be easily extensible to new algorithms. For example, in the simplest version of multilevel splitting (MS), the sequence of levels is fixed and is part of the static parameter set $\Psi$. In the adaptive version (AMS), the level sequence is part of the scorecard $\mathscr{S}(n)$ instead. In the ``trying-early'' version (TEAMS) as implemented in @Finkel2024,@finkel2026rare, the advance split time ($A$) is part of $\Psi$, whereas for adaptively timed splitting it would be part of $\mathscr{S}(n)$. One could also sweep over a range of advance split times, in which case $A$ would be replaced by an array $[A_1,A_2,\hdots]$ stored in $\Psi$ [@Finkel2026boosting,@BloinWibe2025], or randomly choosen based on the state of a pseudo-random number generator $\mathscr{G}(n)$ that is part of $\mathscr{S}(n)$ (which usually needs randomness anyway, for resampling ensemble members). 

\subsubsection{A primitive algorithm: \texttt{Branching}}

Since both MS and DMC ensembles have a directed acyclic graph structure, we can consolidate much of the core branching logic (such as children inheriting the right perturbations from their parents at the right time) into a single primitive algorithm with a primitive family tree growing from a single common ancestor.
\begin{itemize}
    \item $\Psi_\text{Br}:\texttt{Branching}<:\texttt{AbstractAlgoParams}$
    \item $\mathscr{S}_\text{Br}:\texttt{BranchingScorecard}<:\texttt{AbstractScorecard}$,
\end{itemize}
with simple placeholder splitting rules. Higher-level algorithms like \texttt{MultilevelSplitting} can then be %constructed by including $\Psi_\text{Br}$ as a field of $\Psi_\text{MS}$ and a collection $[\mathscr{S}_\text{Br1},\mathscr{S}_\text{Br2},\hdots]$ of \texttt{BranchingScorecard} instances as a field of $\mathscr{S}_\text{MS}$, and similarly for DMC. The two differ mainly in the tree shape: In MS, every branch from the same tree terminates at the same time, whereas in DMC, every branch grows from the end of a current leaf and extends the tree's temporal span. They also differ in how trajectories are weighted. Under the MS umbrella, a wide range of further-specialized algorithms are possible, including ensemble boosting, AMS, and TEAMS. The DMC umbrella can include the GKTL algorithm, quantile DMC, and AI-DMC. 

