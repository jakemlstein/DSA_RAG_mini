from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional


# Custom Entity Types
class Legislation(BaseModel):
    """A top-level Legislation like the DSA, this is the highest level of the hierarchy."""

    episode_id: str
    content: str
    source: str


class Chapter(BaseModel):
    """An Chapter of a Legislation, the second level of the hierarchy deliniated in the text by ### **Chapter X** ###"""

    episode_id: str
    content: str
    source: str


class Article(BaseModel):
    """An Article of a Legislation, the third level of the hierarchy deliniated in the text by #### **Article X** ###"""

    episode_id: str
    content: str
    source: str


class Recital(BaseModel):
    """An Recital of a Legislation deliniated in the text by ### **Recital (1)**"""

    episode_id: str
    content: str
    source: str


class Paragraph(BaseModel):
    """A Paragraph of an Article, the fourth level of the hierarchy deliniated in the text by #### **Article X paragraph X**"""

    episode_id: str
    content: str
    source: str


class Sub_Paragraph(BaseModel):
    """A Sub_Paragraph of a Paragraph, the fifth level of the hierarchy deliniated in the text by - **Article X paragraph X sub-paragraph (x)**"""

    episode_id: str
    content: str
    source: str


class Person(BaseModel):
    """A top-level Legislation like the DSA"""

    episode_id: str
    content: str
    source: str


class Actor(BaseModel):
    """A top-level Legislation like the DSA"""

    episode_id: str
    content: str
    source: str


class Requirement(BaseModel):
    """A top-level Legislation like the DSA"""

    episode_id: str
    content: str
    source: str


## Edge Types


class hasPart(BaseModel):
    """has a part lower in the hierarchy."""

    content: Optional[str] = Field(None, description="Content of the part")
    Legislation: Optional[str] = Field(
        None, description="Legislation in which this relation is defined"
    )


class isPartOf(BaseModel):
    """is a part of a larger legislation. that is higher in the hierarchy."""

    content: Optional[str] = Field(None, description="Content of the part")
    Legislation: Optional[str] = Field(
        None, description="Legislation in which this relation is defined"
    )


class requires(BaseModel):
    """a piece of legislation or entity impposes a requirement of another entity"""

    content: Optional[str] = Field(None, description="Content of the part")
    Legislation: Optional[str] = Field(
        None, description="Legislation in which this relation is defined"
    )


class enforces(BaseModel):
    """an entity or actor is responsible for enforcement over."""

    content: Optional[str] = Field(None, description="Content of the part")
    Legislation: Optional[str] = Field(
        None, description="Legislation in which this relation is defined"
    )


class isEnforcedBy(BaseModel):
    """"""

    content: Optional[str] = Field(None, description="Content of the part")
    Legislation: Optional[str] = Field(
        None, description="Legislation in which this relation is defined"
    )


class reports(BaseModel):
    """an entity or actor is responsible for enforcement over."""

    content: Optional[str] = Field(None, description="Content of the part")
    Legislation: Optional[str] = Field(
        None, description="Legislation in which this relation is defined"
    )


class mentions(BaseModel):
    """the text of one entity mentions another entity"""

    content: Optional[str] = Field(None, description="Content of the part")
    Legislation: Optional[str] = Field(
        None, description="Legislation in which this relation is defined"
    )


class relatesTo(BaseModel):
    """has any non-defined relation."""

    content: Optional[str] = Field(None, description="Content of the part")
    Legislation: Optional[str] = Field(
        None, description="Legislation in which this relation is defined"
    )


entity_types = {
    "Legislation": Legislation,
    "Article": Article,
    "Paragraph": Paragraph,
    "Sub_Paragraph": Sub_Paragraph,
    "Recital": Recital,
    "Person": Person,
    "Actor": Actor,
    "Requirement": Requirement,
}

edge_types = {
    "hasPart": hasPart,
    "isPartOf": isPartOf,
    "mentions": mentions,
    "relatesTo": relatesTo,
    "requires": requires,
    "enforces": enforces,
    "isEnforcedBy": isEnforcedBy,
    "reports": reports,
}

edge_type_map = {
    ("Legislation", "Legislation"): [
        "hasPart",
        "isPartOf",
        "mentions",
        "relatesTo",
    ],
    ("Legislation", "Article"): [
        "hasPart",
        "relatesTo",
    ],
    ("Legislation", "Recital"): [
        "hasPart",
    ],
    ("Legislation", "Person"): [
        "mentions",
        "relatesTo",
        "requires",
        "isEnforcedBy",
        "reports",
    ],
    ("Legislation", "Actor"): [
        "mentions",
        "relatesTo",
        "requires",
        "isEnforcedBy",
    ],
    # Article relationships
    ("Article", "Legislation"): [
        "isPartOf",
        "mentions",
        "relatesTo",
    ],
    ("Article", "Paragraph"): [
        "hasPart",
    ],
    ("Article", "Recital"): [
        "mentions",
        "relatesTo",
    ],
    ("Article", "Person"): [
        "mentions",
        "relatesTo",
        "isEnforcedBy",
    ],
    ("Article", "Actor"): [
        "mentions",
        "relatesTo",
    ],
    ("Article", "Requirement"): [
        "mentions",
        "relatesTo",
        "requires",
    ],
    # Paragraph relationships
    ("Paragraph", "Article"): [
        "isPartOf",
        "mentions",
        "relatesTo",
    ],
    ("Paragraph", "Paragraph"): [
        "mentions",
        "relatesTo",
    ],
    ("Paragraph", "Sub_Paragraph"): [
        "hasPart",
    ],
    ("Paragraph", "Recital"): [
        "mentions",
        "relatesTo",
    ],
    ("Paragraph", "Person"): [
        "mentions",
        "relatesTo",
        "requires",
        "isEnforcedBy",
    ],
    ("Paragraph", "Actor"): [
        "mentions",
        "relatesTo",
        "requires",
        "isEnforcedBy",
    ],
    ("Paragraph", "Requirement"): [
        "requires",
    ],
    # Sub_Paragraph relationships
    ("Sub_Paragraph", "Paragraph"): [
        "isPartOf",
        "mentions",
        "relatesTo",
    ],
    ("Sub_Paragraph", "Sub_Paragraph"): [
        "mentions",
        "relatesTo",
    ],
    ("Sub_Paragraph", "Person"): [
        "mentions",
        "relatesTo",
    ],
    ("Sub_Paragraph", "Actor"): [
        "mentions",
        "relatesTo",
    ],
    ("Sub_Paragraph", "Requirement"): [
        "mentions",
        "relatesTo",
        "requires",
    ],
    # Recital relationships
    ("Recital", "Legislation"): [
        "isPartOf",
    ],
    ("Recital", "Article"): [
        "mentions",
        "relatesTo",
    ],
    ("Recital", "Paragraph"): [
        "mentions",
        "relatesTo",
    ],
    ("Recital", "Sub_Paragraph"): [
        "mentions",
        "relatesTo",
    ],
    ("Recital", "Recital"): [
        "mentions",
        "relatesTo",
    ],
    ("Recital", "Person"): [
        "mentions",
        "relatesTo",
        "isEnforcedBy",
    ],
    ("Recital", "Actor"): [
        "mentions",
        "relatesTo",
    ],
    ("Recital", "Requirement"): [
        "mentions",
        "relatesTo",
    ],
    # Person relationships
    ("Person", "Person"): [
        "relatesTo",
    ],
    ("Person", "Actor"): [
        "relatesTo",
    ],
    ("Person", "Requirement"): [
        "mentions",
        "relatesTo",
        "requires",
        "reports",
    ],
    # Actor relationships
    ("Actor", "Legislation"): [
        "relatesTo",
    ],
    ("Actor", "Article"): [
        "relatesTo",
    ],
    ("Actor", "Paragraph"): [
        "relatesTo",
    ],
    ("Actor", "Sub_Paragraph"): [
        "relatesTo",
    ],
    ("Actor", "Recital"): [
        "relatesTo",
    ],
    ("Actor", "Person"): [
        "relatesTo",
    ],
    ("Actor", "Actor"): [
        "relatesTo",
    ],
    ("Actor", "Requirement"): [
        "relatesTo",
        "enforces",
    ],
    # Requirement relationships
    ("Requirement", "Article"): [
        "relatesTo",
        "isEnforcedBy",
    ],
    ("Requirement", "Paragraph"): [
        "relatesTo",
        "enforces",
        "isEnforcedBy",
    ],
    ("Requirement", "Sub_Paragraph"): [
        "relatesTo",
        "enforces",
        "isEnforcedBy",
    ],
    ("Requirement", "Recital"): [
        "mentions",
        "relatesTo",
    ],
    ("Requirement", "Person"): [
        "relatesTo",
        "requires",
        "isEnforcedBy",
    ],
    ("Requirement", "Actor"): [
        "relatesTo",
        "requires",
        "isEnforcedBy",
    ],
    ("Requirement", "Requirement"): [
        "mentions",
        "relatesTo",
    ],
}
