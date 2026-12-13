from collections import defaultdict


class DeltaState:

    def __init__(
        self,
        chromosome,
        valid_combinations,
        course_sizes=None,
        room_capacities=None,
        forbidden_slots=None,
        conflicting_pairs=None
    ):
        self.genes = list(chromosome)

        self.course_sizes = course_sizes or {}
        self.room_capacities = room_capacities or {}
        self.forbidden_slots = set(tuple(x) for x in (forbidden_slots or []))
        self.conflicting_pairs = set(
            tuple(sorted((str(a), str(b)))) for a, b in (conflicting_pairs or [])
        )

        self.partners = defaultdict(set)
        for course_a, course_b in valid_combinations:
            self.partners[course_a].add(course_b)
            self.partners[course_b].add(course_a)

        self.lecturer_count = defaultdict(int)
        self.batch_count = defaultdict(int)
        self.room_count = defaultdict(int)
        self.course_time_count = defaultdict(int)
        self.batch_day_slots = defaultdict(lambda: defaultdict(int))

        self.hard = 0
        self.overlap = 0
        self.gap_total = 0
        self.gap_of = {}

        for gene in self.genes:
            self._add(gene)

        self.gap_total = 0
        for key in list(self.batch_day_slots.keys()):
            self.gap_of[key] = self._gaps(key)
            self.gap_total += self.gap_of[key]

    @property
    def soft(self):
        return self.overlap + self.gap_total

    def key(self):
        return (self.hard, self.soft)

    def _gaps(self, batch_day):
        slots = self.batch_day_slots[batch_day]
        used = [s for s, c in slots.items() if c > 0]
        if len(used) < 2:
            return 0
        return (max(used) - min(used) + 1) - len(used)

    def _refresh_gaps(self, batch_day):
        new = self._gaps(batch_day)
        self.gap_total += new - self.gap_of.get(batch_day, 0)
        self.gap_of[batch_day] = new

    def _single_gene_hard(self, gene, t):
        hard = 0
        if self.room_capacities:
            req = self.course_sizes.get(str(gene.course_id), 0)
            cap = self.room_capacities.get(str(gene.room_id), 0)
            if cap < req:
                hard += 1
        if self.forbidden_slots:
            if (
                    str(gene.course_id),
                    int(gene.day),
                    int(gene.timeslot)
            ) in self.forbidden_slots:
                hard += 1
        return hard

    def _add(self, gene):
        t = (gene.day, gene.timeslot)

        for counter, k in (
                (self.lecturer_count, (gene.lecturer_id, t)),
                (self.batch_count, (gene.batch_id, t)),
                (self.room_count, (gene.room_id, t)),
        ):
            if counter[k] >= 1:
                self.hard += 1
            counter[k] += 1

        self.hard += self._single_gene_hard(gene, t)

        ck = (gene.course_id, t)
        if self.course_time_count[ck] == 0:
            for other in self.partners.get(gene.course_id, ()):
                if self.course_time_count[(other, t)] > 0:
                    self.overlap += 1
        self.course_time_count[ck] += 1

        if self.conflicting_pairs:
            for other in self.partners.get(
                    gene.course_id,
                    ()
            ):
                if self.course_time_count[(other, t)] > 0:
                    self.hard += 1

        self.batch_day_slots[(gene.batch_id, gene.day)][gene.timeslot] += 1

    def _remove(self, gene):
        t = (gene.day, gene.timeslot)

        for counter, k in (
                (self.lecturer_count, (gene.lecturer_id, t)),
                (self.batch_count, (gene.batch_id, t)),
                (self.room_count, (gene.room_id, t)),
        ):
            counter[k] -= 1
            if counter[k] >= 1:
                self.hard -= 1

        self.hard -= self._single_gene_hard(gene, t)

        ck = (gene.course_id, t)
        self.course_time_count[ck] -= 1
        if self.course_time_count[ck] == 0:
            for other in self.partners.get(gene.course_id, ()):
                if self.course_time_count[(other, t)] > 0:
                    self.overlap -= 1

        if self.conflicting_pairs:
            for other in self.partners.get(gene.course_id, ()):
                if self.course_time_count[(other, t)] > 0:
                    self.hard -= 1

        self.batch_day_slots[(gene.batch_id, gene.day)][gene.timeslot] -= 1

    def set_gene(self, index, new_gene):
        old_gene = self.genes[index]
        self._remove(old_gene)
        self._add(new_gene)
        self.genes[index] = new_gene
        self._refresh_gaps((old_gene.batch_id, old_gene.day))
        self._refresh_gaps((new_gene.batch_id, new_gene.day))

    def chromosome(self):
        return list(self.genes)