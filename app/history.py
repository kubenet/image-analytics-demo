"""
In-memory хранение истории результатов анализа изображений
"""

from datetime import datetime
from typing import List, Optional
import uuid
from pydantic import BaseModel

class HistoryResult(BaseModel):
    id: str  
    timestamp: datetime
    task: str  # classify or detect
    source: str
    model: str
    result: dict


class HistoryStore:
    """Простое хранилище истории операций"""

    def __init__(self):
        self._entires: list[HistoryResult] =[]
        self._max_size = 100

    def add(self, task: str, source: str,
        model: str, result: dict
        ) -> HistoryResult:

        if len(self._entires) >= self._max_size:
            return "in-memory maximun history records"
        
        entry = HistoryResult (
                id=str(uuid.uuid4()),  
                timestamp=datetime.now(),
                task=task,
                source=source,
                model=model,
                result=result 
        ) 

        self._entires.append(entry)
        return entry 

    def get_history(self, entry_id: str) -> Optional[HistoryResult]:

        for history in self._entires:
            if history.id == entry_id:
                return history
        return None

    def get_history_all(self) -> List[HistoryResult]:
    
            return self._entires

historyStore = HistoryStore()
