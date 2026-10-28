"""Physical issuer domains and forward issue frontiers, without source traversal."""
from dataclasses import replace

from ....dependency_pass.geometry import Box, intersection, subtract
from ....participant_domains import ParticipantDomain, integer, participant_domain
from ...conservative.contracts import IssueRelation
from ...conservative.policy import decide_dependency


class IssueFrontier:
    def __init__(self, edges):
        self.edges, self.records, self.first, self.findings = edges, [], [], []

    def statement(self, entries, exits, domain):
        if not entries:
            return
        remaining, updated = None if domain.box is None else [domain.box], []
        for prior_exits, prior in self.records:
            comparable = (prior.frame == domain.frame and prior.box is not None and domain.box is not None
                          and len(prior.box.bounds) == len(domain.box.bounds))
            decision = decide_dependency(IssueRelation(prior, domain,
                reason='P1 sequential issuer candidate; unknown domains/occurrence are retained'))
            if decision.disposition == 'emit':
                for source in prior_exits:
                    for target in entries:
                        self.edges.add(source, target, source_event='start', kind='issue_order',
                            decision=decision, evidence='P1 sequential issuer candidates')
            if comparable and prior.definite and remaining is not None:
                remaining = [part for old in remaining for part in subtract(old, prior.box)]
            parts = subtract(prior.box, domain.box) if comparable and domain.definite else (prior.box,)
            updated.extend((prior_exits, replace(prior, box=part, full_cta=False)) for part in parts)
        self.first.extend((tuple(entries), replace(domain, box=part, full_cta=False))
                          for part in ((None,) if remaining is None else remaining))
        updated.append((tuple(exits), domain))
        self.records = updated

    def fork(self):
        child = IssueFrontier(self.edges)
        child.records, child.first, child.findings = list(self.records), list(self.first), list(self.findings)
        return child

    def join(self, branches):
        for name in ('records', 'first', 'findings'):
            setattr(self, name, list(dict.fromkeys(item for branch in branches for item in getattr(branch, name))))
