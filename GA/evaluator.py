from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple


@dataclass(frozen=True)
class LectureGene:
    """Represents a single scheduled class (Gene) in the chromosome."""

    course_id: str
    lecturer_id: str
    batch_id: str
    room_id: str
    day: int  # e.g., 0 = Sunday, 1 = Monday, ..., 4 = Thursday
    timeslot: int  # e.g., 0 = 8:00 AM, 1 = 9:00 AM, ..., 7 = 3:00 PM


class TimetableEvaluator:
    """Evaluates a timetable chromosome based on hard and soft constraints.

    Used by both Genetic Algorithm (GA) and Memetic Algorithm (MA).
    """

    def __init__(
        self,
        valid_combinations: Set[Tuple[str, str]],
        course_sizes=None,
        room_capacities=None,
        forbidden_slots=None,
        course_min_days=None,
        conflicting_pairs=None,
        hard_penalty: int = 1000,
        soft_penalty: int = 10,
    ):
        """
        Args:
            valid_combinations: Set of course pairs that students should be able
                                to take together without time clashes.
            hard_penalty: High penalty weight for hard constraint violations.
            soft_penalty: Lower penalty weight for soft constraint violations.
        """
        self.valid_combinations = valid_combinations
        self.course_sizes = course_sizes or {}
        self.room_capacities = room_capacities or {}
        self.forbidden_slots = set(tuple(x) for x in (forbidden_slots or []))
        self.course_min_days = course_min_days or {}
        self.conflicting_pairs = set(tuple(sorted((str(a), str(b)))) for a, b in (conflicting_pairs or []))
        self.hard_penalty = hard_penalty
        self.soft_penalty = soft_penalty

    def evaluate_hard_constraints(self, timetable: List[LectureGene]) -> int:
        """Calculates violations for hard constraints:

1. Zero lecturer clashes at the same day and timeslot.
2. Zero student batch clashes at the same day and timeslot.
3. Zero room clashes at the same day and timeslot.
        """
        violations = 0
        lecturer_schedule = set()
        batch_schedule = set()
        room_schedule = set()

        for gene in timetable:
            time_key = (gene.day, gene.timeslot)

            # 1. Check Lecturer Clash
            if (gene.lecturer_id, time_key) in lecturer_schedule:
                violations += 1
            else:
                lecturer_schedule.add((gene.lecturer_id, time_key))

            # 2. Check Student Batch Clash
            if (gene.batch_id, time_key) in batch_schedule:
                violations += 1
            else:
                batch_schedule.add((gene.batch_id, time_key))

            # 3. Check Room Clash
            if (gene.room_id, time_key) in room_schedule:
                violations += 1
            else:
                room_schedule.add((gene.room_id, time_key))

            # 4. Room capacity must fit all students in the course.
            required = self.course_sizes.get(str(gene.course_id), 0)
            available = self.room_capacities.get(str(gene.room_id), 0)
            if available < required:
                violations += 1

            # 5. A course cannot be scheduled in a forbidden slot.
            if (str(gene.course_id), int(gene.day), int(gene.timeslot)) in self.forbidden_slots:
                violations += 1
        #for course-pair overlap problem
        if self.conflicting_pairs:
            course_slots: Dict[str, Set[Tuple[int, int]]] = defaultdict(set)
            for gene in timetable:
                course_slots[str(gene.course_id)].add((gene.day, gene.timeslot))

            for a, b in self.conflicting_pairs:
                violations += len(course_slots.get(a, set()) & course_slots.get(b, set()))

        return violations

    def evaluate_soft_constraints(self, timetable: List[LectureGene]) -> int:
        """Calculates violations for soft constraints:

1. Valid course combinations: Courses in valid_combinations must not
        overlap.
2. Compact schedules: Minimize idle gaps (free hours) between classes
        for batches.
        """
        violations = 0

        # Map each course to all its scheduled (day, timeslot) pairs
        course_times: Dict[str, Set[Tuple[int, int]]] = defaultdict(set)

        # Map each (batch_id, day) to a list of scheduled timeslots
        batch_daily_slots: Dict[Tuple[str, int], List[int]] = defaultdict(list)

        for gene in timetable:
            course_times[gene.course_id].add((gene.day, gene.timeslot))
            batch_daily_slots[(gene.batch_id, gene.day)].append(gene.timeslot)

        # 1. Check Valid Course Combinations (Electives / Cross-department combinations)
        for course_a, course_b in self.valid_combinations:
            # Find intersection of timeslots between the two courses
            overlapping_slots = course_times[course_a].intersection(
                course_times[course_b]
            )
            violations += len(overlapping_slots)

        # 2. Respect the minimum number of distinct teaching days per course.
        course_days = defaultdict(set)
        for gene in timetable:
            course_days[gene.course_id].add(gene.day)
        for course_id, minimum in self.course_min_days.items():
            missing = max(0, int(minimum) - len(course_days.get(course_id, set())))
            violations += missing

        # 3. Check Schedule Compactness (Minimize gaps for student batches)
        for (batch_id, day), slots in batch_daily_slots.items():
            if len(slots) > 1:
                sorted_slots = sorted(slots)
                # Calculate idle hours between the first and last class of the day
                for i in range(len(sorted_slots) - 1):
                    gap = (sorted_slots[i + 1] - sorted_slots[i]) - 1
                    if gap > 0:
                        violations += gap

        return violations

    def calculate_fitness(
        self, timetable: List[LectureGene]
    ) -> Tuple[float, Dict[str, int]]:
        """Computes the overall fitness score (higher is better, max = 1.0).

        Also returns a breakdown of penalties for debugging and local search
        (MA).
        """
        hard_violations = self.evaluate_hard_constraints(timetable)
        soft_violations = self.evaluate_soft_constraints(timetable)

        total_penalty = (hard_violations * self.hard_penalty) + (
            soft_violations * self.soft_penalty
        )

        # Normalize fitness between 0 and 1 (1.0 means zero violations)
        fitness_score = 1.0 / (1.0 + total_penalty)

        details = {
            "hard_violations": hard_violations,
            "soft_violations": soft_violations,
            "total_penalty": total_penalty,
        }
        return fitness_score, details


# ==========================================
# Example Usage & Testing
# ==========================================
if __name__ == "__main__":
    # Define valid course combinations that students might choose together
    valid_course_pairs = {("CS101", "MATH201"), ("CS102", "PHYS101")}

    # Initialize the evaluator
    evaluator = TimetableEvaluator(valid_combinations=valid_course_pairs)

    # Sample Chromosome (A candidate timetable)
    sample_timetable = [
        # Batch A has CS101 on Day 0, Slot 0 (8:00 AM)
        LectureGene("CS101", "DR_AHMED", "BATCH_A", "ROOM_1", day=0, timeslot=0),
        # Batch A has CS102 on Day 0, Slot 3 (11:00 AM) -> Creates a 2-hour gap (Soft Violation)
        LectureGene("CS102", "DR_SARA", "BATCH_A", "ROOM_2", day=0, timeslot=3),
        # Batch B has MATH201 on Day 0, Slot 0 -> Clashes with CS101 valid combination (Soft Violation)
        LectureGene(
            "MATH201", "DR_OMAR", "BATCH_B", "ROOM_3", day=0, timeslot=0
        ),
        # DR_AHMED is assigned to ROOM_1 at Day 0, Slot 0 again -> Lecturer & Room Clash (2 Hard Violations)
        LectureGene(
            "CS205", "DR_AHMED", "BATCH_C", "ROOM_1", day=0, timeslot=0
        ),
    ]

    fitness, breakdown = evaluator.calculate_fitness(sample_timetable)

    print(f"Fitness Score: {fitness:.6f}")
    print(f"Breakdown: {breakdown}")
