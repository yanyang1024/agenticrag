from typing import List, Dict, Any, Optional
from loguru import logger
from crewai import Agent, Task, Crew
from crewai.tools import BaseTool

from models.document_models import SearchResult, ContentType, QueryRequest, QueryResponse
from tools.local_vector_database import LocalVectorDatabase
from tools.local_multimodal_embedder import LocalMultimodalEmbedder
from tools.local_llm import LocalLLM
from config.config import config

class LocalDocumentSearchTool(BaseTool):
    """Tool for searching the local document knowledge base"""
    
    name: str = "search_documents"
    description: str = "Search the local multimodal document knowledge base for relevant information"
    
    def __init__(self, vector_db: LocalVectorDatabase, embedder: LocalMultimodalEmbedder):
        super().__init__()
        self.vector_db = vector_db
        self.embedder = embedder
    
    def _run(self, query: str, content_types: Optional[List[str]] = None, limit: int = 5) -> str:
        """Search the knowledge base and return formatted results"""
        try:
            logger.info(f"Searching documents for: {query}")
            
            # Get query embedding
            query_embedding = self.embedder.get_query_embedding(query)
            
            # Convert content types if provided
            content_type_objects = None
            if content_types:
                content_type_objects = [ContentType(ct) for ct in content_types]
            
            # Search vector database
            search_results = self.vector_db.search(
                query_embedding=query_embedding,
                limit=limit,
                content_types=content_type_objects
            )
            
            # Format results
            if not search_results:
                return "No relevant documents found."
            
            formatted_results = []
            for result in search_results:
                relevance = result.relevance_score * 100
                formatted_results.append(
                    f"Source: {result.source_file} (Page {result.page_number})\n"
                    f"Content Type: {result.content_type.value}\n"
                    f"Relevance: {relevance:.1f}%\n"
                    f"Content: {result.content[:300]}...\n"
                    f"---"
                )
            
            return "\n".join(formatted_results)
            
        except Exception as e:
            logger.error(f"Error in document search: {e}")
            return f"Error searching documents: {str(e)}"

class LocalDocumentAnalysisAgent:
    """Local Document Analysis Agent for multimodal PDF RAG"""
    
    def __init__(self, vector_db: LocalVectorDatabase, embedder: LocalMultimodalEmbedder, llm: LocalLLM):
        self.vector_db = vector_db
        self.embedder = embedder
        self.llm = llm
        self.search_tool = LocalDocumentSearchTool(vector_db, embedder)
    
    def create_research_agent(self) -> Agent:
        """Create research agent for information retrieval"""
        return Agent(
            role="Document Research Specialist",
            goal="Find the most relevant information from the local multimodal document knowledge base to answer user queries",
            backstory="""You are an expert at analyzing queries and searching through local multimodal document 
            knowledge bases. You excel at understanding the context of questions and finding relevant 
            information from text, tables, and images. You pay special attention to document structure, 
            page numbers, and content types to provide comprehensive search results.""",
            tools=[self.search_tool],
            verbose=True,
            allow_delegation=False,
            max_iter=3,
            memory=True
        )
    
    def create_analysis_agent(self) -> Agent:
        """Create analysis agent for content analysis"""
        return Agent(
            role="Content Analysis Expert",
            goal="Analyze and synthesize information from multiple document sources to provide comprehensive insights",
            backstory="""You are a specialist in analyzing and synthesizing information from various 
            document types including technical documents, reports, tables, and images. You excel at 
            understanding relationships between different pieces of information and can provide 
            detailed analysis with proper citations and context.""",
            tools=[self.search_tool],
            verbose=True,
            allow_delegation=False,
            max_iter=3,
            memory=True
        )
    
    def create_response_agent(self) -> Agent:
        """Create response agent for final answer generation"""
        return Agent(
            role="Response Generation Specialist",
            goal="Generate comprehensive, accurate, and well-structured responses based on retrieved document information",
            backstory="""You are an expert at creating clear, informative, and well-structured responses 
            based on information retrieved from documents. You excel at synthesizing information from 
            multiple sources, maintaining proper citations, and ensuring responses are comprehensive 
            yet concise. You pay special attention to document structure and provide page references 
            when relevant.""",
            tools=[self.search_tool],
            verbose=True,
            allow_delegation=False,
            max_iter=3,
            memory=True
        )
    
    def create_table_analysis_agent(self) -> Agent:
        """Create specialized agent for table analysis"""
        return Agent(
            role="Table Analysis Specialist",
            goal="Analyze and interpret tabular data from documents to provide insights and summaries",
            backstory="""You are a specialist in analyzing tabular data from documents. You excel at 
            understanding table structures, identifying key patterns, and extracting meaningful 
            insights from numerical and categorical data. You can summarize table contents and 
            explain relationships between data points.""",
            tools=[self.search_tool],
            verbose=True,
            allow_delegation=False,
            max_iter=3,
            memory=True
        )
    
    def create_image_analysis_agent(self) -> Agent:
        """Create specialized agent for image analysis"""
        return Agent(
            role="Image Analysis Specialist",
            goal="Analyze and describe images from documents to provide visual insights and context",
            backstory="""You are a specialist in analyzing images from documents. You excel at 
            describing visual content, identifying key elements, and providing context for how 
            images relate to the surrounding text. You can extract meaningful information from 
            charts, diagrams, photos, and other visual elements.""",
            tools=[self.search_tool],
            verbose=True,
            allow_delegation=False,
            max_iter=3,
            memory=True
        )

class LocalDocumentTaskFactory:
    """Factory for creating local document analysis tasks"""
    
    def __init__(self, llm: LocalLLM):
        self.llm = llm
    
    def create_research_task(self, query: str, agent: Agent) -> Task:
        """Create research task for information gathering"""
        return Task(
            description=f"""Search for information relevant to: '{query}'. 
            Use the search_documents tool to find the most relevant context from the knowledge base.
            Focus on finding comprehensive information from text, tables, and images.
            Pay attention to document structure and page references.""",
            agent=agent,
            expected_output="Detailed information from the knowledge base with proper citations and page references"
        )
    
    def create_analysis_task(self, query: str, agent: Agent) -> Task:
        """Create analysis task for content analysis"""
        return Task(
            description=f"""Analyze the retrieved information for: '{query}'.
            Synthesize information from multiple sources and identify key patterns or relationships.
            Provide detailed analysis with proper context and citations.""",
            agent=agent,
            expected_output="Comprehensive analysis with insights and relationships between different information sources"
        )
    
    def create_response_task(self, query: str, agent: Agent) -> Task:
        """Create response task for final answer generation"""
        return Task(
            description=f"""Based on the research and analysis findings, generate a comprehensive 
            response to: '{query}'. Ensure the response is well-structured, informative, and 
            includes proper citations with page references when available.""",
            agent=agent,
            expected_output="A well-structured, comprehensive response with proper citations and page references"
        )
    
    def create_table_analysis_task(self, query: str, agent: Agent) -> Task:
        """Create specialized task for table analysis"""
        return Task(
            description=f"""Analyze tabular data relevant to: '{query}'.
            Focus on finding and interpreting tables, charts, and structured data.
            Provide insights about data patterns, trends, and key findings.""",
            agent=agent,
            expected_output="Detailed analysis of tabular data with insights and key findings"
        )
    
    def create_image_analysis_task(self, query: str, agent: Agent) -> Task:
        """Create specialized task for image analysis"""
        return Task(
            description=f"""Analyze images and visual content relevant to: '{query}'.
            Focus on finding and describing images, charts, diagrams, and other visual elements.
            Provide context for how visual content relates to the query.""",
            agent=agent,
            expected_output="Detailed description and analysis of visual content with context"
        )

class LocalDocumentCrewManager:
    """Manager for local document analysis crews"""
    
    def __init__(self, vector_db: LocalVectorDatabase, embedder: LocalMultimodalEmbedder, llm: LocalLLM):
        self.vector_db = vector_db
        self.embedder = embedder
        self.llm = llm
        self.agent_factory = LocalDocumentAnalysisAgent(vector_db, embedder, llm)
        self.task_factory = LocalDocumentTaskFactory(llm)
    
    def create_standard_crew(self, query: str) -> Crew:
        """Create standard crew for general document analysis"""
        # Create agents
        research_agent = self.agent_factory.create_research_agent()
        analysis_agent = self.agent_factory.create_analysis_agent()
        response_agent = self.agent_factory.create_response_agent()
        
        # Create tasks
        research_task = self.task_factory.create_research_task(query, research_agent)
        analysis_task = self.task_factory.create_analysis_task(query, analysis_agent)
        response_task = self.task_factory.create_response_task(query, response_agent)
        
        # Create crew
        return Crew(
            agents=[research_agent, analysis_agent, response_agent],
            tasks=[research_task, analysis_task, response_task],
            verbose=True,
            memory=True
        )
    
    def create_multimodal_crew(self, query: str) -> Crew:
        """Create crew specialized for multimodal analysis"""
        # Create agents
        research_agent = self.agent_factory.create_research_agent()
        table_agent = self.agent_factory.create_table_analysis_agent()
        image_agent = self.agent_factory.create_image_analysis_agent()
        response_agent = self.agent_factory.create_response_agent()
        
        # Create tasks
        research_task = self.task_factory.create_research_task(query, research_agent)
        table_task = self.task_factory.create_table_analysis_task(query, table_agent)
        image_task = self.task_factory.create_image_analysis_task(query, image_agent)
        response_task = self.task_factory.create_response_task(query, response_agent)
        
        # Create crew
        return Crew(
            agents=[research_agent, table_agent, image_agent, response_agent],
            tasks=[research_task, table_task, image_task, response_task],
            verbose=True,
            memory=True
        )
    
    def execute_query(self, query: str, multimodal: bool = False) -> str:
        """Execute query using appropriate crew"""
        try:
            if multimodal:
                crew = self.create_multimodal_crew(query)
            else:
                crew = self.create_standard_crew(query)
            
            result = crew.kickoff()
            return str(result)
            
        except Exception as e:
            logger.error(f"Error executing query: {e}")
            # Fallback to direct LLM response
            try:
                # Get search results first
                query_embedding = self.embedder.get_query_embedding(query)
                search_results = self.vector_db.search(query_embedding=query_embedding, limit=5)
                
                # Convert to dict format
                results_dict = []
                for result in search_results:
                    results_dict.append({
                        "content": result.content,
                        "source_file": result.source_file,
                        "page_number": result.page_number,
                        "relevance_score": result.relevance_score
                    })
                
                # Generate response using LLM directly
                return self.llm.generate_analysis(query, results_dict)
                
            except Exception as fallback_error:
                logger.error(f"Fallback error: {fallback_error}")
                return f"Error processing query: {str(e)}"
