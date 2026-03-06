from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

class StudyMemory:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        # Study knowledge base — multiple subjects
        docs = [
            # MATHEMATICS
            Document(page_content="Pythagoras theorem states that in a right triangle, the square of the hypotenuse equals the sum of squares of the other two sides. Formula: a² + b² = c²", metadata={"subject": "Mathematics"}),
            Document(page_content="Quadratic formula solves ax² + bx + c = 0. Solution: x = (-b ± √(b²-4ac)) / 2a. The discriminant b²-4ac determines number of solutions.", metadata={"subject": "Mathematics"}),
            Document(page_content="Derivative rules: power rule d/dx(xⁿ) = nxⁿ⁻¹, product rule d/dx(uv) = u'v + uv', chain rule d/dx(f(g(x))) = f'(g(x)) × g'(x)", metadata={"subject": "Mathematics"}),
            Document(page_content="Probability formula: P(event) = favorable outcomes / total outcomes. P(A and B) = P(A) × P(B) for independent events. P(A or B) = P(A) + P(B) - P(A and B)", metadata={"subject": "Mathematics"}),

            # PHYSICS
            Document(page_content="Newton's three laws of motion: 1) Object stays at rest unless force applied. 2) F = ma (Force equals mass times acceleration). 3) Every action has equal and opposite reaction.", metadata={"subject": "Physics"}),
            Document(page_content="Ohm's Law states V = IR where V is voltage in volts, I is current in amperes, R is resistance in ohms. Power formula: P = VI = I²R = V²/R", metadata={"subject": "Physics"}),
            Document(page_content="Einstein's theory of relativity: E = mc² where E is energy, m is mass, c is speed of light (3×10⁸ m/s). Mass and energy are interchangeable.", metadata={"subject": "Physics"}),
            Document(page_content="Laws of thermodynamics: 1st law - energy cannot be created or destroyed. 2nd law - entropy always increases. 3rd law - entropy approaches zero at absolute zero temperature.", metadata={"subject": "Physics"}),

            # CHEMISTRY
            Document(page_content="Periodic table groups: Group 1 are alkali metals (very reactive). Group 17 are halogens. Group 18 are noble gases (unreactive). Period number indicates number of electron shells.", metadata={"subject": "Chemistry"}),
            Document(page_content="Chemical bonding types: Ionic bonding transfers electrons between metals and nonmetals. Covalent bonding shares electrons between nonmetals. Metallic bonding is electron sea model.", metadata={"subject": "Chemistry"}),
            Document(page_content="Acid-base chemistry: Acids have pH below 7 and donate H+ ions. Bases have pH above 7 and accept H+ ions. Neutralization: acid + base → salt + water.", metadata={"subject": "Chemistry"}),

            # BIOLOGY
            Document(page_content="Cell organelles: Nucleus controls cell activities and contains DNA. Mitochondria produces energy (ATP) through respiration. Ribosomes synthesize proteins. Cell membrane controls what enters and exits.", metadata={"subject": "Biology"}),
            Document(page_content="DNA structure is a double helix with four bases: Adenine pairs with Thymine, Cytosine pairs with Guanine. DNA replication occurs during cell division.", metadata={"subject": "Biology"}),
            Document(page_content="Photosynthesis equation: 6CO₂ + 6H₂O + light energy → C₆H₁₂O₆ + 6O₂. Occurs in chloroplasts. Light reactions happen in thylakoid, dark reactions in stroma.", metadata={"subject": "Biology"}),
            Document(page_content="Human digestive system: Mouth (chewing, saliva), stomach (acid digestion), small intestine (nutrient absorption), large intestine (water absorption), rectum (waste removal).", metadata={"subject": "Biology"}),

            # HISTORY
            Document(page_content="World War 2 lasted from 1939 to 1945. Started when Germany invaded Poland. Allied powers (USA, UK, USSR) defeated Axis powers (Germany, Italy, Japan). Ended with atomic bombs on Hiroshima and Nagasaki.", metadata={"subject": "History"}),
            Document(page_content="Industrial Revolution began in Britain in 1760s. Key inventions: steam engine by James Watt, spinning jenny by James Hargreaves. Shifted society from agriculture to manufacturing.", metadata={"subject": "History"}),

            # COMPUTER SCIENCE
            Document(page_content="Sorting algorithms: Bubble sort O(n²), Merge sort O(n log n), Quick sort O(n log n) average. Binary search runs in O(log n) on sorted arrays.", metadata={"subject": "Computer Science"}),
            Document(page_content="Object oriented programming principles: Encapsulation hides data inside classes. Inheritance allows child class to reuse parent class code. Polymorphism allows same method to behave differently. Abstraction hides complexity.", metadata={"subject": "Computer Science"}),
        ]

        self.vectorstore = FAISS.from_documents(docs, self.embeddings)

    def search(self, query: str, k: int = 3) -> list:
        results = self.vectorstore.similarity_search(query, k=k)
        return [
            {
                "content": doc.page_content,
                "subject": doc.metadata.get("subject", "General")
            }
            for doc in results
        ]
    