"""
model.py — Kydd Security Dilemma ABM  (Mesa 3.x)
==================================================
KyddModel subclasses mesa.Model and orchestrates the full simulation:
agent creation, round sequencing, payoff accounting, and data collection.

The substantive per-agent logic (decision rule, Bayesian belief update,
belief contagion) lives in agents.py.  This file handles the round-level
coordination: pairing agents, computing the population cooperation rate δ_t,
calling the agent methods in the correct order, and recording outcomes.

Mesa 3.x notes
--------------
- Inherits mesa.Model.  self.rng is a numpy Generator provided by Mesa;
  no manual np.random.default_rng() call needed.
- No scheduler class (RandomActivation etc. no longer exist in 3.x).
  Agents register automatically on creation.  self.agents is an AgentSet.
- DataCollector replaces the manual history dict.  Outcome variables are
  exposed as model attributes (self.delta_t etc.) so DataCollector
  reporters can read them with simple lambdas.
- run() is removed.  Mesa (and batch_run) drive the loop by calling
  model.step() repeatedly.  self.running = False signals when to stop.
- batch_run compatibility: all variable parameters must be accepted as
  __init__ keyword arguments.  seed/rng is handled by Mesa externally.

Round architecture — step() delegates to five discrete helpers
--------------------------------------------------------------
1. _pair_agents()       — random shuffle into N//2 dyads
2. _collect_actions()   — simultaneous decisions using start-of-round beliefs
3. _compute_delta_t()   — S-type cooperation rate (used as Bayesian likelihood)
4. _resolve_round()     — payoffs, belief updates, contagion, per-pair counts
5. _record_outcomes()   — aggregate statistics and DataCollector snapshot
"""

from __future__ import annotations

import numpy as np
from typing import Any, Dict, List, Tuple

import mesa
from mesa import DataCollector

from agents import KyddAgent


class KyddModel(mesa.Model):
    """
    Agent-based model of Kydd's Security Dilemma.  Mesa 3.x version.

    Parameters
    ----------
    N               : total agents in the population
    n_expansionists : number of E-type (always-defect) agents; the key
                      treatment variable — represents greedy/revisionist states
    T               : number of rounds to simulate
    g_bar           : log-normal mean for gain parameter draws
    l_bar           : log-normal mean for loss parameter draws
    c_bar           : log-normal mean for conflict-cost parameter draws
    phi_scale       : scales first-mover advantage φ ∈ [0, 1].
                      0 = no offensive advantage anywhere in the population;
                      1 = full range of φ values
    epsilon_bar     : signal error rate ε̄ ∈ [0.05, 0.45].
                      Controls how informative observed actions are.
    contagion_alpha : gossip strength α ∈ [0, 1].
                      After each dyadic interaction, agents share beliefs about
                      common third parties.  0 = no contagion (baseline model).
    seed            : RNG seed for direct use; batch_run overrides this with
                      its own automatically managed seeds.
    """

    def __init__(
        self,
        N: int = 195,
        n_expansionists: int = 30,
        T: int = 300,
        g_bar: float = 2.0,
        l_bar: float = 2.0,
        c_bar: float = 1.0,
        phi_scale: float = 1.0,
        epsilon_bar: float = 0.25,
        contagion_alpha: float = 0.0,
        seed: int | None = None,
    ) -> None:
        # Pass the seed to Mesa, which creates self.rng (a numpy Generator).
        # When called from batch_run, Mesa ignores this and injects its own rng.
        super().__init__(rng=seed)

        # Store and validate all parameters
        self.N               = max(N, 2)                                         # minimum 2 agents to form a dyad
        self.n_expansionists = int(np.clip(n_expansionists, 0, self.N - 1))      # at least one security seeker must exist
        self.T               = max(T, 1)
        self.g_bar           = g_bar
        self.l_bar           = l_bar
        self.c_bar           = c_bar
        self.phi_scale       = float(np.clip(phi_scale, 0.0, 1.0))
        self.epsilon_bar     = float(np.clip(epsilon_bar, 0.05, 0.45))
        self.contagion_alpha = float(np.clip(contagion_alpha, 0.0, 1.0))

        # ── Outcome attributes ────────────────────────────────────────────
        # These are written at the end of every step() call and read by the
        # DataCollector reporters.  Initialized to sensible pre-simulation
        # values so a step-0 collection wouldn't cause a KeyError.
        self.delta_t          : float = float(self.N - self.n_expansionists) / self.N  # initial estimate: true S proportion
        self.ss_coop_rate     : float = 0.0   # mutual cooperation rate among S-S pairs
        self.se_exploit_rate  : float = 0.0   # rate at which S agents cooperate when facing E agents
        self.conflict_rate    : float = 0.0   # fraction of all dyads ending in mutual defection
        self.mean_belief_S    : float = 0.5   # mean posterior P(S) held about S-type agents
        self.mean_belief_E    : float = 0.5   # mean posterior P(S) held about E-type agents
        self.belief_std_S     : float = 0.0   # cross-agent dispersion of beliefs about S types
        self.belief_std_E     : float = 0.0   # cross-agent dispersion of beliefs about E types
        self.trust_trap_rate  : float = 0.0   # fraction of S-S dyads where BOTH agents are below threshold
        self.mean_payoff_S    : float = 0.0   # mean cumulative payoff across all S agents
        self.mean_payoff_E    : float = 0.0   # mean cumulative payoff across all E agents

        # ── DataCollector ─────────────────────────────────────────────────
        # Each reporter is a lambda that reads a model attribute.
        # batch_run requires self.datacollector to exist before step() is called.
        # data_collection_period=-1 in batch_run means collect is called once
        # at the final step; for direct use, collect() is called inside step().
        self.datacollector = DataCollector(
            model_reporters={
                "delta_t":         lambda m: m.delta_t,
                "ss_coop_rate":    lambda m: m.ss_coop_rate,
                "se_exploit_rate": lambda m: m.se_exploit_rate,
                "conflict_rate":   lambda m: m.conflict_rate,
                "mean_belief_S":   lambda m: m.mean_belief_S,
                "mean_belief_E":   lambda m: m.mean_belief_E,
                "belief_std_S":    lambda m: m.belief_std_S,
                "belief_std_E":    lambda m: m.belief_std_E,
                "trust_trap_rate": lambda m: m.trust_trap_rate,
                "mean_payoff_S":   lambda m: m.mean_payoff_S,
                "mean_payoff_E":   lambda m: m.mean_payoff_E,
            }
        )

        # ── Create agents ─────────────────────────────────────────────────
        # Agent creation also sets initial beliefs and thresholds.
        # Agents auto-register in self.agents (a Mesa AgentSet) on creation.
        self._initialize_agents()

    # ------------------------------------------------------------------ #
    # Initialization                                                        #
    # ------------------------------------------------------------------ #

    def _initialize_agents(self) -> None:
        """
        Create N agents, assign types, draw payoff parameters consistent with
        each type, and set heterogeneous initial beliefs and trust thresholds.

        Type assignment: n_expansionists agents are randomly placed in the
        population; the rest are security seekers.  This spatial randomness
        means expansionists are not clustered — they are distributed evenly
        across the interaction pool.

        Parameter draws:
            π  ~ U(0.4, 0.6)           — near-equal military capability
            φ  ~ U(0, phi_scale·φ_max)  — first-mover advantage, bounded so
                                          π+φ < 1 and π−φ > 0 (valid payoffs)
            l  ~ LogNormal(log(l̄), 0.5) — loss from exploitation
            c  ~ LogNormal(log(c̄), 0.5) — cost of conflict

            g* = (c + l) / (π + φ) − l  — type boundary: above this, defection
                                           is always dominant (expansionist)
            g_S ~ U(0, 0.95·g*)         — security seeker: g strictly below boundary
            g_E = g* + excess           — expansionist: g strictly above boundary

        Initial beliefs: U(0,1) for all pairs — complete uncertainty.
        Thresholds: computed analytically from payoff parameters; fixed forever.
        direct_contacts: empty for all agents — no interaction history yet.
        """
        rng = self.rng
        n_s = self.N - self.n_expansionists  # number of security seekers

        # Create the type list and shuffle it so expansionists are
        # randomly distributed throughout the population, not clustered
        types = ["S"] * n_s + ["E"] * self.n_expansionists
        rng.shuffle(types)

        for agent_type in types:
            # Draw base parameters
            pi      = float(rng.uniform(0.4, 0.6))
            phi_max = min(pi, 1.0 - pi) * 0.90  # 10% headroom from boundary conditions
            phi     = float(rng.uniform(0.0, self.phi_scale * phi_max))
            l       = float(rng.lognormal(mean=np.log(max(self.l_bar, 0.01)), sigma=0.5))
            c       = float(rng.lognormal(mean=np.log(max(self.c_bar, 0.01)), sigma=0.5))

            # Compute the type boundary g*
            # At g = g*, DC payoff = 0, so defection gains nothing from exploiting
            # a cooperator.  S agents must have g < g*; E agents must have g > g*.
            g_star = max((c + l) / (pi + phi) - l, 1e-4)

            if agent_type == "E":
                # Expansionist: draw g above the boundary so defection dominates
                g = g_star + float(rng.uniform(0.05, max(self.g_bar, 0.1)))
            else:
                # Security seeker: draw g strictly below the boundary (0.95·g*)
                # to keep distance from the expansionist edge
                upper = max(g_star * 0.95, 1e-4)
                g = float(rng.uniform(1e-4, upper))

            g = max(g, 1e-6)  # numerical floor — g must be strictly positive

            # Creating a KyddAgent automatically registers it in self.agents
            KyddAgent(self, g, l, pi, phi, c, agent_type)

        # ── Initial beliefs and thresholds for all ordered pairs ─────────
        # Every agent starts with a random prior about every other agent.
        # Thresholds are computed from payoff parameters and never change.
        agent_list = self.agents.to_list()
        for ai in agent_list:
            for aj in agent_list:
                if ai.unique_id == aj.unique_id:
                    continue  # no self-beliefs
                # Heterogeneous priors: maximum uncertainty at start
                ai.beliefs[aj.unique_id]    = float(rng.uniform(0.0, 1.0))
                # Threshold depends on j's first-mover advantage (j's φ affects
                # how bad it is for i to be exploited by j)
                ai.thresholds[aj.unique_id] = ai.compute_threshold(aj.phi)

    # ------------------------------------------------------------------ #
    # Round helpers — each does exactly one thing                          #
    # ------------------------------------------------------------------ #

    def _pair_agents(self, agent_list: List[KyddAgent]) -> tuple:
        """
        Stage 1: Randomly shuffle agents into N//2 dyads.

        Returns (pairs, n_pairs) where pairs is a list of (agent_i, agent_j)
        tuples.  One agent is left unpaired if N is odd.  Random pairing
        means there is no fixed network — every agent meets every other
        agent with equal probability across rounds.
        """
        indices = list(range(len(agent_list)))
        self.rng.shuffle(indices)
        n_pairs = len(agent_list) // 2
        pairs = [
            (agent_list[indices[2 * k]], agent_list[indices[2 * k + 1]])
            for k in range(n_pairs)
        ]
        return pairs, n_pairs

    def _collect_actions(self, pairs: list) -> Dict[tuple, tuple]:
        """
        Stage 2: Collect simultaneous decisions from all dyads.

        Each agent calls decide() using its start-of-round beliefs before
        any outcomes are revealed.  Storing all decisions in a dict before
        proceeding enforces simultaneity — no agent can react to its
        partner's choice within the same round.

        Returns actions dict: (uid_i, uid_j) → (action_i, action_j, agent_i, agent_j).
        The agent references are stored alongside actions to avoid repeated lookups.
        """
        actions: Dict[tuple, tuple] = {}
        for ai, aj in pairs:
            a_i = ai.decide(aj.unique_id)
            a_j = aj.decide(ai.unique_id)
            actions[(ai.unique_id, aj.unique_id)] = (a_i, a_j, ai, aj)
        return actions

    def _compute_delta_t(self, actions: Dict[tuple, tuple]) -> float:
        """
        Stage 3: Compute δ_t — fraction of S-type agents who cooperated.

        Computed BEFORE any belief updates so it reflects the decisions
        that were actually made, not post-hoc revised posteriors.  δ_t
        is passed to each agent's update_belief() call as the population-
        level likelihood: P(observe D | S) = 1 − δ_t.  When δ_t is low,
        defection is common even among security-seekers, so a defection
        signal becomes less diagnostic of expansionist type.

        Note: δ_t is computed using true type labels (a model-level oracle).
        Agents receive it as a shared parameter rather than inferring it
        from observed aggregate behavior — a simplifying assumption
        discussed in the paper.
        """
        s_act = s_coop = 0
        for a_i, a_j, ai, aj in actions.values():
            if ai.agent_type == "S":
                s_act  += 1
                s_coop += int(a_i == "C")
            if aj.agent_type == "S":
                s_act  += 1
                s_coop += int(a_j == "C")
        return s_coop / s_act if s_act > 0 else 0.0

    def _resolve_round(self, actions: Dict[tuple, tuple], delta_t: float) -> Dict[str, int]:
        """
        Stage 4: Resolve payoffs, update beliefs, apply contagion.

        For each dyad in sequence:
          a) Compute payoffs from the action pair and each agent's payoff matrix.
          b) Accumulate payoffs into each agent's cumulative_payoff running total.
          c) Each agent calls update_belief() on its partner — Bayesian posterior
             update using delta_t as the S-cooperation likelihood parameter.
             This is the substantive per-agent inference step; logic lives in
             agents.py.
          d) If contagion_alpha > 0, agents call share_beliefs() to pool
             assessments of common third parties.  Logic lives in agents.py.
          e) Tally per-pair outcome counters for aggregate reporting.

        Returns a counters dict consumed by _record_outcomes().
        """
        ss_pairs = ss_mc = se_pairs = se_exploit = conflict = 0

        for a_i, a_j, ai, aj in actions.values():

            # ── Payoff realization ────────────────────────────────────────
            _, CD_i, DC_i, DD_i = ai.payoff_matrix(aj.phi)
            _, CD_j, DC_j, DD_j = aj.payoff_matrix(ai.phi)

            if a_i == "C" and a_j == "C":
                pay_i, pay_j = 0.0, 0.0       # mutual cooperation: reference payoff
            elif a_i == "C" and a_j == "D":
                pay_i, pay_j = CD_i, DC_j     # i exploited, j exploits
            elif a_i == "D" and a_j == "C":
                pay_i, pay_j = DC_i, CD_j     # i exploits, j exploited
            else:
                pay_i, pay_j = DD_i, DD_j     # mutual defection: costly conflict

            ai.cumulative_payoff += pay_i
            aj.cumulative_payoff += pay_j

            # ── Bayesian belief update (agent method in agents.py) ────────
            ai.update_belief(aj.unique_id, a_j, delta_t, self.epsilon_bar)
            aj.update_belief(ai.unique_id, a_i, delta_t, self.epsilon_bar)

            # ── Belief contagion (agent method in agents.py) ──────────────
            # Runs only when α > 0; at α = 0 this is the bilateral-only model.
            if self.contagion_alpha > 0.0:
                ai.share_beliefs(aj, self.contagion_alpha)

            # ── Per-pair outcome tallies ───────────────────────────────────
            if ai.agent_type == "S" and aj.agent_type == "S":
                ss_pairs += 1
                ss_mc    += int(a_i == "C" and a_j == "C")

            if ai.agent_type == "E" and aj.agent_type == "S":
                se_pairs   += 1
                se_exploit += int(a_j == "C")
            elif ai.agent_type == "S" and aj.agent_type == "E":
                se_pairs   += 1
                se_exploit += int(a_i == "C")

            conflict += int(a_i == "D" and a_j == "D")

        return {
            "ss_pairs":   ss_pairs,
            "ss_mc":      ss_mc,
            "se_pairs":   se_pairs,
            "se_exploit": se_exploit,
            "conflict":   conflict,
        }

    def _record_outcomes(
        self,
        counters: Dict[str, int],
        agent_list: List[KyddAgent],
        delta_t: float,
        n_pairs: int,
    ) -> None:
        """
        Stage 5: Compute aggregate statistics and snapshot the DataCollector.

        Reads per-pair counters from _resolve_round() and the full agent list
        to compute population-level outcome variables, then writes them to
        model attributes so DataCollector lambdas can read them.

        Outcome variables written
        -------------------------
        delta_t          : S-type cooperation rate this round (from stage 3)
        ss_coop_rate     : mutual cooperation rate among S-S dyads
        se_exploit_rate  : fraction of S-E dyads where S cooperated (exploited)
        conflict_rate    : fraction of all dyads ending in mutual defection
        mean_belief_S/E  : mean posterior P(S) about each type, across all pairs
        belief_std_S/E   : cross-agent dispersion of those posteriors
        trust_trap_rate  : fraction of all S-S pairs where BOTH agents are below
                           their cooperation threshold — the core outcome variable
        mean_payoff_S/E  : mean cumulative payoff by type (welfare comparison)
        """
        ss_pairs   = counters["ss_pairs"]
        ss_mc      = counters["ss_mc"]
        se_pairs   = counters["se_pairs"]
        se_exploit = counters["se_exploit"]
        conflict   = counters["conflict"]

        self.delta_t         = delta_t
        self.ss_coop_rate    = ss_mc      / ss_pairs if ss_pairs > 0 else 0.0
        self.se_exploit_rate = se_exploit / se_pairs if se_pairs > 0 else 0.0
        self.conflict_rate   = conflict   / n_pairs  if n_pairs  > 0 else 0.0

        s_agents = [a for a in agent_list if a.agent_type == "S"]
        e_agents = [a for a in agent_list if a.agent_type == "E"]

        # Belief distributions: collect all observer-target posteriors by type.
        # High std = heterogeneous local beliefs (cascade still propagating).
        # Low std  = population-wide consensus (trust or distrust has settled).
        b_about_s = [
            ai.beliefs[aj.unique_id]
            for aj in s_agents
            for ai in agent_list
            if ai.unique_id != aj.unique_id and aj.unique_id in ai.beliefs
        ]
        b_about_e = [
            ai.beliefs[aj.unique_id]
            for aj in e_agents
            for ai in agent_list
            if ai.unique_id != aj.unique_id and aj.unique_id in ai.beliefs
        ]

        self.mean_belief_S = float(np.mean(b_about_s)) if b_about_s else 0.5
        self.mean_belief_E = float(np.mean(b_about_e)) if b_about_e else 0.5
        self.belief_std_S  = float(np.std(b_about_s))  if len(b_about_s) > 1 else 0.0
        self.belief_std_E  = float(np.std(b_about_e))  if len(b_about_e) > 1 else 0.0

        # Trust trap: all unique S-S pairs where BOTH agents are below threshold.
        # Operates over the full population, not just dyads paired this round,
        # to capture latent mutual distrust between agents who haven't recently met.
        trap = total_ss = 0
        for idx_a, ai in enumerate(s_agents):
            for aj in s_agents[idx_a + 1:]:
                total_ss += 1
                b_ij = ai.beliefs.get(aj.unique_id, 0.5)
                b_ji = aj.beliefs.get(ai.unique_id, 0.5)
                m_ij = ai.thresholds.get(aj.unique_id, 1.0)
                m_ji = aj.thresholds.get(ai.unique_id, 1.0)
                if b_ij < m_ij and b_ji < m_ji:
                    trap += 1
        self.trust_trap_rate = trap / total_ss if total_ss > 0 else 0.0

        self.mean_payoff_S = float(np.mean([a.cumulative_payoff for a in s_agents])) if s_agents else 0.0
        self.mean_payoff_E = float(np.mean([a.cumulative_payoff for a in e_agents])) if e_agents else 0.0

        self.datacollector.collect(self)

    # ------------------------------------------------------------------ #
    # Main step — orchestrates the five round helpers in sequence          #
    # ------------------------------------------------------------------ #

    def step(self) -> None:
        """
        Execute one full round by delegating to five discrete helper methods.

        Mesa and batch_run call this method repeatedly up to max_steps.
        self.running = False signals Mesa to stop the loop after T rounds.

        Ordering is critical: actions must be collected before δ_t is
        computed, and δ_t must be computed before belief updates, so that
        the likelihood parameter reflects the information state that existed
        when decisions were made.
        """
        agent_list: List[KyddAgent] = self.agents.to_list()

        pairs, n_pairs = self._pair_agents(agent_list)
        actions        = self._collect_actions(pairs)
        delta_t        = self._compute_delta_t(actions)
        counters       = self._resolve_round(actions, delta_t)
        self._record_outcomes(counters, agent_list, delta_t, n_pairs)

        if self.steps >= self.T:
            self.running = False

    # ------------------------------------------------------------------ #
    # Convenience: time-series dataframe                                   #
    # ------------------------------------------------------------------ #

    def get_history(self):
        """
        Return a pandas DataFrame of all recorded rounds.
        Index = step number (0 … T-1); columns = all model_reporter names.

        Usage (direct run):
            model = KyddModel(N=195, n_expansionists=30, T=300)
            model.run_model()
            df = model.get_history()
        """
        return self.datacollector.get_model_vars_dataframe()

    # ------------------------------------------------------------------ #
    # Convenience: final-round summary dict                                #
    # ------------------------------------------------------------------ #

    def summary(self) -> Dict[str, Any]:
        """
        Return a dict snapshot of the final recorded round's statistics,
        plus population-level descriptors.  Used by the Solara UI sidebar.
        The 'final_' prefix on outcome keys mirrors the standalone API.
        """
        df = self.get_history()
        if df.empty:
            return {}

        last = df.iloc[-1]   # final round's recorded values

        # Population-level descriptors computed from agent attributes directly
        mean_phi      = float(np.mean([a.phi for a in self.agents.to_list()]))
        mean_contacts = float(np.mean([len(a.direct_contacts) for a in self.agents.to_list()]))

        return {
            "n_agents":           self.N,
            "n_security_seekers": self.N - self.n_expansionists,
            "n_expansionists":    self.n_expansionists,
            "pct_expansionists":  100.0 * self.n_expansionists / self.N,
            "phi_scale":          self.phi_scale,
            "mean_phi":           mean_phi,          # actual mean φ across all agents
            "epsilon_bar":        self.epsilon_bar,
            "contagion_alpha":    self.contagion_alpha,
            "mean_contacts":      mean_contacts,     # mean number of distinct partners met
            # Prefix final_ on all DataCollector outcome variables
            **{f"final_{k}": float(v) for k, v in last.items()},
        }
