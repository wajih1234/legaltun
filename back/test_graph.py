# test_graph_rag.py

import requests
import json
import time

API_URL = "http://localhost:5001/api/query"

questions = [
    # QUESTIONS FACILES
    "Quelle fonction occupe Rachid Amri ?",
    "Qui remplace Lotfi Fradi ?",
    "Qui a été nommé administrateur représentant l'État à la Tunisian Saudi Bank ?",
    "Qui remplace Amel Zaoui ?",
    "Quel est le statut de l'hôpital régional Mahmoud El Matri ?",
    "Qui est chargé des fonctions d'inspecteur au ministère de l'environnement ?",
    "Quelle organisation exploite les voies ferrées à Tunis ?",
    "Qui remplace Monsieur Mohamed Adel Souissi ?",
    "Quel décret fixe l'organisation de l'École nationale d'administration ?",
    "Combien de postes sont à pourvoir pour le concours de gestionnaire conseiller de documents et d'archives ?",
    "Quelle est la date de clôture des candidatures pour le concours au ministère de la justice ?",
    "Qui a été révoquée par l'arrêté de la ministre de la justice du 2 mars 2026 ?",
    "Quel service est rattaché à l'hôpital régional de Msaken ?",
    "Qui a été nommée conservateur général des bibliothèques ou de documentation ?",
    "Où est situé l'hôpital régional Mahmoud El Matri ?",
    "Qui a été nommé analyste général ?",
    "Quel arrêté a modifié l'arrêté du ministre des finances du 25 mars 2019 ?",
    "Qui est Besma Loukil et dans quelle banque a-t-elle été nommée ?",
    "Combien d'apprenants sont prévus pour le cycle de formation en commissionnaire en douane ?",
    "Quelle école assure la formation en commissionnaire en douane ?",
    "Qui a été chargé par l'arrêté du ministre de l'environnement du 24 février 2026 ?",

    # QUESTIONS DIFFICILES
    "Quelles personnes ont été nommées administrateur représentant l'État dans des banques, et qui ont-elles remplacé ?",
    "Quels services hospitaliers ont été reconnus à vocation universitaire et dans quel hôpital se trouvent-ils ?",
    "Quelle est la hiérarchie complète depuis le chef de service d'exploitation des réseaux jusqu'au ministère de la jeunesse et des sports ?",
    "Quels décrets ont été modifiés ou complétés en lien avec les structures sanitaires publiques ?",
    "Quelles personnes ont à la fois une fonction et un grade dans ce graphe ?",
    "Quelle est la chaîne hiérarchique complète depuis la sous-direction du secteur privé de la santé jusqu'à la direction de la santé ?",
    "Quelles institutions ont à la fois des fonctions rattachées et ont pris des décisions officielles ?",
    "Quels arrêtés ont modifié d'autres arrêtés et quel est l'effet de cette modification ?",
    "Quelles personnes ont été nommées à des fonctions dans des banques et qui ont-elles remplacé dans ces postes ?",
    "Quels immeubles sont situés dans la délégation de Menzel Jemil et dans quel secteur se trouvent-ils exactement ?",
    "Quelles sont toutes les décisions prises par l'Instance supérieure indépendante pour les élections et quelles procédures concernent-elles ?",
    "Quels corps professionnels exercent dans des établissements hospitaliers et quelles personnes leur appartiennent ?",
    "Quels décrets ont à la fois fixé un statut ET ont été modifiés par un autre décret ?",
    "Quelle est la chaîne complète de la session de formation depuis l'objectif visé jusqu'à l'institution organisatrice ?",
    "Pour chaque arrêté conjoint du 4 mars 2026, quels services ont été reconnus à vocation universitaire et dans quel hôpital ?",
    "Quelle est la relation entre le décret n° 2014-1039 et le décret gouvernemental n° 2018-416 et quel est leur objet commun ?",
    "Quelles sont toutes les personnes dont les fonctions ont été mises fin par un arrêté du ministre de l'éducation du 6 mars 2026 ?",
    "Quelle est la chaîne complète depuis la convention de concession des chemins de fer jusqu'aux sociétés qui exploitent les voies ferrées ?",
    "Quelles fonctions appartiennent à la direction générale d'inspection et d'évaluation et quelles personnes les occupent ?"
]
def test_all_questions():
    results_log = []
    
    print(f"Testing {len(questions)} questions against Graph RAG...\n")
    print("=" * 60)

    for i, question in enumerate(questions, 1):
        print(f"\n[{i}/40] Q: {question}")
        
        try:
            response = requests.post(
                API_URL,
                json={"question": question},
                timeout=30
            )
            
            data = response.json()
            
            answer  = data.get("answer", "N/A")
            cypher  = data.get("cypher", "N/A")
            count   = data.get("count", 0)
            results = data.get("results", [])

            print(f"     Cypher  : {cypher}")
            print(f"     Results : {count} node(s) found")
            print(f"     Answer  : {answer}")

            results_log.append({
                "index"   : i,
                "question": question,
                "cypher"  : cypher,
                "count"   : count,
                "results" : results,
                "answer"  : answer,
                "status"  : "ok"
            })

        except requests.exceptions.Timeout:
            print("     ERROR: timeout")
            results_log.append({
                "index"   : i,
                "question": question,
                "status"  : "timeout"
            })

        except Exception as e:
            print(f"     ERROR: {e}")
            results_log.append({
                "index"   : i,
                "question": question,
                "status"  : f"error: {str(e)}"
            })

        #  delay to avoid hammering the API
        time.sleep(0.8)

    with open("graph_rag_results.txt", "w", encoding="utf-8") as f:
     for r in results_log:
        f.write(f"[{r['index']}] {r['question']}\n")
        f.write(f"  Status  : {r['status']}\n")
        if r['status'] == 'ok':
            f.write(f"  Cypher  : {r.get('cypher', 'N/A')}\n")
            f.write(f"  Count   : {r.get('count', 0)}\n")
            f.write(f"  Answer  : {r.get('answer', 'N/A')}\n")
        f.write("\n")
    print(f"\nFull results saved to graph_rag_results.txt")


if __name__ == "__main__":
    test_all_questions()