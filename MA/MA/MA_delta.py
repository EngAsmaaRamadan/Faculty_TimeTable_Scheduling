"""
Member 4 - Delta (incremental) evaluation for the MA local search
==================================================================

Full evaluation re-checks the whole timetable after every tiny move.
Local search tries thousands of tiny moves, so this is slow.

Delta evaluation (recommended by Burke et al. for memetic timetabling)
keeps counters of the current timetable and, when ONE lecture moves,
updates only the parts of the score that this lecture touches.

It counts exactly the same violations as evaluator.py:
    hard: lecturer clash, batch clash, room clash at the same (day, slot)
    soft: overlapping (day, slot) of courses in valid_combinations
          + idle gaps between lectures of a batch on the same day
test_MA.py checks that both give identical numbers.

If the team changes evaluator.py, set use_delta_evaluation=False in the
MA (or update this file) so the local search keeps matching the fitness.
"""

from collections import defaultdict


class DeltaState:

    def __init__(self, chromosome, valid_combinations):
        self.genes = list(chromosome)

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

    # ---------- score ----------

    @property
    def soft(self):
        return self.overlap + self.gap_total

    def key(self):
        return (self.hard, self.soft)

    # ---------- helpers ----------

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

        ck = (gene.course_id, t)
        if self.course_time_count[ck] == 0:
            for other in self.partners.get(gene.course_id, ()):
                if self.course_time_count[(other, t)] > 0:
                    self.overlap += 1
        self.course_time_count[ck] += 1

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

        ck = (gene.course_id, t)
        self.course_time_count[ck] -= 1
        if self.course_time_count[ck] == 0:
            for other in self.partners.get(gene.course_id, ()):
                if self.course_time_count[(other, t)] > 0:
                    self.overlap -= 1

        self.batch_day_slots[(gene.batch_id, gene.day)][gene.timeslot] -= 1

    # ---------- moves ----------

    def set_gene(self, index, new_gene):
        """Replace gene `index` and update the score incrementally."""
        old_gene = self.genes[index]

        self._remove(old_gene)
        self._add(new_gene)
        self.genes[index] = new_gene

        self._refresh_gaps((old_gene.batch_id, old_gene.day))
        self._refresh_gaps((new_gene.batch_id, new_gene.day))

    def chromosome(self):
        return list(self.genes)
